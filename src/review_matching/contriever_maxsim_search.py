"""Exhaustive catalog scoring and stage-boundary negative mining."""

import time

import numpy as np
import torch

from .bm25 import deterministic_top_k
from .contriever_maxsim_data import sample_candidates
from .contriever_maxsim_model import (encode_padded, encode_pooled, encode_projected_pool, score_tile,
                                    select_by_score)
from .dense import rank_batch
from .lora_model import retrieval_scores
from .maxsim import pooled_scores
from .maxsim_experiment import atomic_npz


@torch.inference_mode()
def frozen_search(encoder, data, tokens, config, device, log, *, sync_batches=False):
    settings = config["evaluation"]
    depth = config["mining"]["source_depth"]
    log("frozen_encode", products=len(tokens.products), reviews=len(tokens.reviews))
    products = encode_pooled(encoder, tokens, tokens.products, settings["encode_batch"], device,
                             kind="products", log=log, sync_batches=sync_batches)
    rows = np.concatenate((data.train, data.valid))
    reviews = encode_pooled(encoder, tokens, [tokens.reviews[i] for i in tokens.review_rows(rows).ravel()],
                            settings["encode_batch"], device, kind="reviews", log=log,
                            sync_batches=sync_batches).reshape(len(rows), 5, -1)
    dense = np.empty((len(data.train), depth), dtype=np.int32)
    ranks = []
    started = time.perf_counter()
    log("frozen_search", done=0, total=len(rows), seconds=0.0)
    for start in range(0, len(rows), 32):
        scores = retrieval_scores(reviews[start:start + 32], products, "top3").cpu().numpy()
        for i, (query, values) in enumerate(zip(rows[start:start + len(scores)], scores), start):
            if i < len(data.train):
                eligible = data.eligible(data.random, query)
                dense[i] = eligible[deterministic_top_k(values[eligible], depth)]
            else:
                ranks.append(rank_batch(values[None], data.gold[[query]], 1)[2][0])
        done = start + len(scores)
        if start % 1024 == 0 or done == len(rows):
            log("frozen_search", done=done, total=len(rows), seconds=round(time.perf_counter() - started, 1))
    return dense, np.asarray(ranks, dtype=np.int32)


class CatalogCache:
    def __init__(self, model, tokens, config, device, dtype, catalog_device):
        self.model = model
        self.tokens = tokens
        self.config = config
        self.device = device
        self.dtype = dtype
        self.tile = config["evaluation"]["doc_tile"]
        self.encode_batch = config["evaluation"]["encode_batch"]
        self.scoring = config.get("scoring", "maxsim")
        location = device if catalog_device == "gpu" else torch.device("cpu")
        if self.scoring == "pooled":
            self.products = encode_projected_pool(model, tokens, tokens.products, config["doc_length"],
                                                  self.encode_batch, device, location, dtype)
            self.mask = None
        else:
            # CUDA MaxSim uses compact storage, even when Pascal scores in FP32.
            storage_dtype = torch.float16 if device.type == "cuda" else torch.float32
            self.products, self.mask = encode_padded(model, tokens, tokens.products, config["doc_length"],
                                                    self.encode_batch, device, location, dtype, storage_dtype)

    def queries(self, rows):
        review_rows = self.tokens.review_rows(rows).ravel()
        reviews = [self.tokens.reviews[i] for i in review_rows]
        if self.scoring == "pooled":
            vectors = encode_projected_pool(self.model, self.tokens, reviews, self.config["query_length"],
                                            self.encode_batch, self.device, self.device, self.dtype)
            return vectors.view(len(rows), 5, -1), None
        vectors, mask = encode_padded(self.model, self.tokens, reviews,
                                      self.config["query_length"], self.encode_batch, self.device,
                                      self.device, self.dtype, self.dtype)
        return vectors.view(len(rows), 5, *vectors.shape[1:]), mask.view(len(rows), 5, -1)

    def score(self, reviews, query_mask, selection):
        if self.scoring == "pooled":
            return pooled_scores(reviews, self.products[selection].to(self.device))
        docs = self.products[selection].to(device=self.device, dtype=self.dtype)
        mask = self.mask[selection].to(self.device)
        return score_tile(reviews, query_mask, docs, mask)

    def candidates(self, reviews, query_mask, products):
        blocks = [self.score(reviews, query_mask, products[i:i + self.tile])
                  for i in range(0, len(products), self.tile)]
        return torch.cat(blocks, dim=1).cpu().numpy()


def metrics(ranks, select_k):
    return {"queries": len(ranks), **{f"recall@{k}": float((ranks <= k).mean())
                                     for k in sorted({10, 100, 200, 300, select_k})},
            "mrr@10": float(np.where(ranks <= 10, 1.0 / ranks, 0).mean())}


def log_catalog_cache(cache, log):
    vectors, mask = cache.products, cache.mask
    size = vectors.nbytes + (0 if mask is None else mask.nbytes)
    log("catalog_cache", scoring=cache.scoring, shape=list(vectors.shape), dtype=str(vectors.dtype),
        device=str(vectors.device), bytes=size)


@torch.inference_mode()
def evaluate(model, tokens, data, config, device, dtype, catalog_device, path, identity, log):
    model.eval()
    settings = config["evaluation"]
    rows = data.valid
    top_k = min(settings["save_k"], len(data.catalog))
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if archive["identity"].item() != identity:
                raise ValueError("Evaluation checkpoint identity mismatch")
            ranks = archive["gold_ranks"]
            products = archive["top_rows"]
            values = archive["top_scores"]
            done = int(archive["done"])
    else:
        ranks = np.zeros(len(rows), dtype=np.int32)
        products = np.full((len(rows), top_k), -1, dtype=np.int32)
        values = np.zeros(products.shape, dtype=np.float32)
        done = 0
    if done < len(rows):
        started = time.perf_counter()
        log("validation_encode", products=len(tokens.products), resume_queries=done)
        cache = CatalogCache(model, tokens, config, device, dtype, catalog_device)
        if len(rows) < config.get("validation_count", len(rows)) or cache.scoring == "pooled":
            log_catalog_cache(cache, log)
        batch = settings["query_batch"]
        last_save = done
        for start in range(done, len(rows), batch):
            stop = min(start + batch, len(rows))
            queries = rows[start:stop]
            reviews, query_mask = cache.queries(queries)
            scores = torch.cat([cache.score(reviews, query_mask, slice(left, left + cache.tile))
                                for left in range(0, len(data.catalog), cache.tile)], dim=1).cpu().numpy()
            products[start:stop], values[start:stop], ranks[start:stop] = rank_batch(scores, data.gold[queries], top_k)
            if stop - last_save >= settings["progress_every"] or stop == len(rows):
                atomic_npz(path, identity=identity, done=stop, gold_ranks=ranks, top_rows=products,
                           top_scores=values, query_rows=rows)
                last_save = stop
                log("validation", done=stop, total=len(rows), seconds=round(time.perf_counter() - started, 1))
    return metrics(ranks, settings["select_k"])


@torch.inference_mode()
def mine(model, tokens, data, config, device, dtype, catalog_device, dense, path, identity, log):
    model.eval()
    n = len(data.train)
    same_width = max(len(pool) for pool in data.same_path)
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if archive["identity"].item() != identity:
                raise ValueError("Mining checkpoint identity mismatch")
            global_pool, same_pool = archive["global_pool"], archive["same_pool"]
            done = int(archive["done"])
    else:
        global_pool = np.full((n, 2 * config["mining"]["source_depth"]), -1, dtype=np.int32)
        same_pool = np.full((n, same_width), -1, dtype=np.int32)
        done = 0
    if done == n:
        return global_pool, same_pool

    log("mining_encode", products=len(tokens.products), resume_queries=done)
    cache = CatalogCache(model, tokens, config, device, dtype, catalog_device)
    batch = config["evaluation"]["query_batch"]
    for start in range(done, n, batch):
        stop = min(start + batch, n)
        reviews, masks = cache.queries(data.train[start:stop])
        for j, i in enumerate(range(start, stop)):
            query = data.train[i]
            glob = data.eligible(np.union1d(dense[i], data.bm25[i]), query)
            same = data.eligible(data.same_path[data.labels[query]], query)
            combined = np.union1d(glob, same)
            mask = None if masks is None else masks[j:j + 1]
            scores = cache.candidates(reviews[j:j + 1], mask, combined)[0]
            if not np.isfinite(scores).all():
                raise FloatingPointError("Non-finite mining scores")
            global_pool[i, :len(glob)] = select_by_score(scores[np.searchsorted(combined, glob)], glob, len(glob))
            same_pool[i, :len(same)] = select_by_score(scores[np.searchsorted(combined, same)], same, len(same))
        if stop - done >= 500 or stop == n:
            atomic_npz(path, identity=identity, done=stop, global_pool=global_pool, same_pool=same_pool)
            done = stop
            log("mining", done=stop, total=n)

    # Score each stage with the same checkpoint on a fixed training-only probe.
    probe = np.sort(np.random.default_rng(config["seed"]).choice(
        n, min(n, config["mining"]["probe_count"]), replace=False))
    for stage in config["curriculum"]:
        margins, same_count, fallback_count = [], 0, 0
        for row in probe:
            selected, fallbacks = sample_candidates(data, row, stage["through_epoch"], stage, config,
                                                      dense, global_pool, same_pool)
            query = data.train[row]
            reviews, mask = cache.queries([query])
            scores = cache.candidates(reviews, mask, np.asarray(selected))[0]
            margins.extend((scores[0] - scores[1:]).tolist())
            same_count += int((data.label_by_product[selected[1:]] == data.labels[query]).sum())
            fallback_count += fallbacks
        log("mining_probe", through_epoch=stage["through_epoch"], queries=len(probe),
            margin_p10_p50_p90=np.percentile(margins, [10, 50, 90]).tolist(),
            negative_above_gold=float((np.asarray(margins) < 0).mean()),
            same_fraction=same_count / len(margins), fallbacks=fallback_count)
    return global_pool, same_pool
