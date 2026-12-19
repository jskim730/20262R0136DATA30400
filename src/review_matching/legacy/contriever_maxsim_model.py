"""Shared Contriever encoder and training/evaluation scoring."""

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .category_hierarchy import PathHead
from .dense_experiment import resolve
from .lora_model import attach_lora, listwise_loss
from .ltr_training import autocast
from .maxsim import maxsim_scores, pool_content, pooled_scores, top3_reviews
from .zeroshot_biencoder import load_encoder


def frozen_encoder(config, device):
    spec = {"model_id": config["model_id"], "revision": config["revision"],
            "pooling": "mean", "normalize": False,
            "use_safetensors": False if config["model_id"] == "facebook/contriever-msmarco" else None}
    settings = {"max_length": max(config["query_length"], config["doc_length"]),
                "product_fields": config["product_fields"]}
    return load_encoder(spec, settings, str(device), "float32", config["evaluation"]["encode_batch"],
                        resolve(config["cache_dir"]))


class Retriever(nn.Module):
    def __init__(self, encoder, taxonomy, config, *, full_finetuning=False):
        super().__init__()
        if full_finetuning:
            self.encoder = encoder
            self.encoder.backbone.requires_grad_(True)
            self.encoder.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            self.encoder = attach_lora(encoder, config["lora"], gradient_checkpointing=True)
        width = encoder.backbone.config.hidden_size
        self.projection = nn.Linear(width, config["projection_dim"], bias=False)
        self.query_category = PathHead(width, taxonomy, config["category"], "conditional")
        self.doc_category = PathHead(width, taxonomy, config["category"], "conditional")

    def merge_lora_for_training(self):
        self.encoder.backbone = self.encoder.backbone.merge_and_unload(safe_merge=True)
        self.encoder.backbone.requires_grad_(True)

    def encode(self, batch, dtype, pooled=True):
        ids, attention, content = batch
        with autocast(ids.device, dtype):
            hidden = self.encoder.backbone(input_ids=ids, attention_mask=attention).last_hidden_state
            projected = self.projection(hidden)
        vectors = F.normalize(projected.float(), dim=-1).to(dtype)
        mean = None
        if pooled:
            mean = hidden.float().masked_fill(~content[..., None], 0).sum(1) / content.sum(1, keepdim=True)
        return vectors, content, mean

    def trainable_state(self):
        return {name: parameter.detach().cpu() for name, parameter in self.named_parameters()
                if parameter.requires_grad}

    @torch.no_grad()
    def restore_trainable(self, state):
        params = {name: value for name, value in self.named_parameters() if value.requires_grad}
        if params.keys() != state.keys():
            raise ValueError("Checkpoint trainable parameters differ")
        for name, value in state.items():
            params[name].copy_(value)


def train_losses(model, tokens, query, candidates, label, config, device, dtype):
    review_rows = tokens.review_rows([query])[0]
    return losses_for_rows(model, tokens, [tokens.reviews[i] for i in review_rows],
                           [tokens.products[i] for i in candidates], label, config, device, dtype)


def losses_for_rows(model, tokens, review_rows, product_rows, label, config, device, dtype):
    chunk = config["training"]["encode_chunk"]
    use_pooled = config.get("scoring", "maxsim") == "pooled"
    review_parts, means, lengths = [], [], []
    for start in range(0, len(review_rows), chunk):
        features = tokens.batch(review_rows[start:start + chunk], device)
        vectors, content, mean = model.encode(features, dtype)
        if use_pooled:
            review_parts.append(pool_content(vectors, content))
        else:
            review_parts.append(vectors[content])
            lengths.extend(content.sum(1).tolist())
        means.append(mean)
    review = torch.cat(review_parts)
    scores = []
    doc_gold_mean = None
    for start in range(0, len(product_rows), chunk):
        features = tokens.batch(product_rows[start:start + chunk], device)
        vectors, content, mean = model.encode(features, dtype, pooled=start == 0)
        if start == 0:
            doc_gold_mean = mean[:1]
        if use_pooled:
            scores.append(pooled_scores(review[None], pool_content(vectors, content))[0])
        else:
            scores.append(top3_reviews(maxsim_scores(review, lengths, vectors, content)))
    ranking = listwise_loss(torch.cat(scores)[None, :], config["temperature"])
    target = torch.tensor([label], device=device, dtype=torch.long)
    # The joint path NLL sums four conditional CEs; divide by four for the level mean.
    query_ce = F.nll_loss(model.query_category(torch.cat(means).mean(0, keepdim=True)), target) / 4
    doc_ce = F.nll_loss(model.doc_category(doc_gold_mean), target) / 4
    return torch.stack((ranking, query_ce, doc_ce))


def score_review_tile(reviews, query_mask, products, doc_mask):
    """[B,5,Lq,D] and [C,Ld,D] -> [C,B,5], before review aggregation."""
    batch, count, width, dim = reviews.shape
    similarities = products.flatten(0, 1) @ reviews.reshape(-1, dim).T
    similarities = similarities.view(len(products), products.shape[1], -1)
    similarities.masked_fill_(~doc_mask[..., None], -torch.inf)
    best = similarities.amax(1).view(len(products), batch, count, width).float()
    best.masked_fill_(~query_mask[None], 0)
    return best.sum(-1) / query_mask.sum(-1)[None]


def score_tile(reviews, query_mask, products, doc_mask):
    """[B,5,Lq,D] and [C,Ld,D] -> [B,C], using one bounded similarity tile."""
    return top3_reviews(score_review_tile(reviews, query_mask, products, doc_mask)).T.contiguous()


@torch.inference_mode()
def encode_padded(model, tokens, rows, limit, batch_size, device, storage_device, dtype, storage_dtype):
    width = max(len(ids) for ids, _ in rows)
    if width > limit:
        raise ValueError("Tokenized input exceeds configured length")
    vectors = torch.zeros((len(rows), width, model.projection.out_features),
                          device=storage_device, dtype=storage_dtype)
    mask = torch.zeros((len(rows), width), device=storage_device, dtype=torch.bool)
    # Sort to reduce encoder padding while retaining catalog order in the cache.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    for start in range(0, len(order), batch_size):
        selected = order[start:start + batch_size]
        batch = tokens.batch([rows[i] for i in selected], device)
        output, valid, _ = model.encode(batch, dtype, pooled=False)
        output = output.to(device=storage_device, dtype=storage_dtype)
        valid = valid.to(storage_device)
        # Deterministic CUDA indexing can copy an entire strided destination view.
        # Pad only the encoded batch and write complete rows into contiguous caches.
        padding = width - output.shape[1]
        if padding:
            output = F.pad(output, (0, 0, 0, padding))
            valid = F.pad(valid, (0, padding), value=False)
        indices = torch.as_tensor(selected, dtype=torch.long, device=storage_device)
        vectors.index_copy_(0, indices, output)
        mask.index_copy_(0, indices, valid)
    return vectors, mask


@torch.inference_mode()
def encode_projected_pool(model, tokens, rows, limit, batch_size, device, storage_device, dtype):
    if max(len(ids) for ids, _ in rows) > limit:
        raise ValueError("Tokenized input exceeds configured length")
    vectors = torch.empty((len(rows), model.projection.out_features), device=storage_device,
                          dtype=torch.float32)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    for start in range(0, len(order), batch_size):
        selected = order[start:start + batch_size]
        batch = tokens.batch([rows[i] for i in selected], device)
        output, valid, _ = model.encode(batch, dtype, pooled=False)
        pooled = pool_content(output, valid).to(storage_device)
        indices = torch.as_tensor(selected, dtype=torch.long, device=storage_device)
        vectors.index_copy_(0, indices, pooled)
    return vectors


@torch.inference_mode()
def encode_pooled(encoder, tokens, rows, batch_size, device, *, kind, log,
                  probe_range=None, replay_prefix=False, sync_batches=False):
    started = time.perf_counter()
    total = len(rows)
    probe_start, stop = probe_range if probe_range is not None else (total, total)
    first = probe_start if probe_range is not None and not replay_prefix else 0
    if first == 0:
        log("frozen_encode_progress", kind=kind, done=0, total=total, batch_size=batch_size, seconds=0.0)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    vectors = torch.empty((total, encoder.backbone.config.hidden_size), device=device)
    stage = "frozen_probe_batch" if probe_range is not None else "frozen_encode_batch"
    for start in range(first, stop, batch_size):
        selected = order[start:start + batch_size]
        done = start + len(selected)
        batch = start // batch_size + 1
        tracing = sync_batches or start >= probe_start
        progress = (batch == 1 or batch % 64 == 0 or done == stop) and start < probe_start
        if tracing:
            log(f"{stage}_start", kind=kind, batch=batch, start=start, stop=done,
                batch_max_tokens=len(rows[selected[-1]][0]))
        ids, attention, _ = tokens.batch([rows[i] for i in selected], device)
        vectors[selected] = encoder({"input_ids": ids, "attention_mask": attention})
        if tracing or progress:
            # Report completed GPU work rather than queued kernels.
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if tracing:
                log(f"{stage}_done", kind=kind, batch=batch, done=done,
                    seconds=round(time.perf_counter() - started, 3))
            if progress:
                log("frozen_encode_progress", kind=kind, done=done, total=total, batch_size=batch_size,
                    batch_max_tokens=ids.shape[1], seconds=round(time.perf_counter() - started, 1))
    if probe_range is None:
        return vectors


def select_by_score(scores, products, depth):
    """Score descending and canonical catalog ID ascending for ties."""
    return products[np.lexsort((products, -scores))[:depth]]
