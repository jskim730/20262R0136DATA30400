"""Compare ColBERTv2 input lengths with exact MaxSim on fixed BM25 candidates."""

import argparse
import json
from pathlib import Path
import string
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, BertModel, BertPreTrainedModel

from .data_contract import current_data_identity
from .dense import paired_comparison, rank_metrics
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .dense_topm import topm_scores
from .encoder_data import product_text, query_texts
from .ltr_data import make_splits
from .maxsim import maxsim_scores
from .maxsim_experiment import candidate_ranks
from .paths import PROJECT_ROOT
from .processed_data import ProcessedSource


class ColBERTEncoder(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        self.linear = nn.Linear(config.hidden_size, 128, bias=False)
        self.post_init()

    def forward(self, input_ids, attention_mask):
        hidden = self.bert(input_ids, attention_mask=attention_mask).last_hidden_state
        return F.normalize(self.linear(hidden).float(), dim=-1)


def load_checkpoint(config, device, cache_dir):
    hub = {"revision": config["revision"], "cache_dir": str(PROJECT_ROOT / cache_dir)}
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], trust_remote_code=False, **hub)
    model, loading = ColBERTEncoder.from_pretrained(config["model_id"], use_safetensors=True,
                                                    output_loading_info=True, **hub)
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Incomplete ColBERT backbone or projection: {loading}")
    return model.to(device).eval(), tokenizer


def evaluation_data(config, query_count):
    source = ProcessedSource()
    catalog, _ = source("catalog")
    queries, _ = source("train_gold")
    identity = current_data_identity()
    bm25 = resolve(config["bm25_run"])
    report = read_json(bm25 / "summary.json")
    files = ("catalog_ids.json", "train_gold/query_ids.json", "train_gold/top_indices.npy")
    check_hashes(bm25, {name: report["artifact_sha256"][name] for name in files})
    product_ids = [row["item_id"] for row in catalog]
    if (report["status"] != "complete"
            or report["catalog_source_sha256"] != identity["source_sha256"]["catalog"]
            or report["datasets"]["train_gold"]["source_sha256"] != identity["source_sha256"]["train_gold"]
            or read_json(bm25 / files[0]) != product_ids
            or read_json(bm25 / files[1]) != [row["query_id"] for row in queries]):
        raise ValueError("BM25 provenance or row order differs from the canonical input")

    positions = {pid: i for i, pid in enumerate(product_ids)}
    gold = np.asarray([positions[row["item_id"]] for row in queries], dtype=np.int64)
    split = config["split"]
    valid = make_splits(gold, split["folds"], split["validation_fraction"], split["seed"])[split["fold"]]["valid"]
    rng = np.random.default_rng(split["seed"])
    selected = np.sort(rng.choice(valid, size=min(query_count, len(valid)), replace=False))
    saved = np.load(bm25 / files[2], mmap_mode="r", allow_pickle=False)
    k = config["candidate_count"]
    if saved.ndim != 2 or len(saved) != len(queries) or not 10 <= k <= saved.shape[1]:
        raise ValueError("Invalid BM25 candidate depth or row count")
    candidates = saved[selected, :k]
    if (np.any(candidates < 0) or np.any(candidates >= len(catalog))
            or np.any(np.diff(np.sort(candidates, axis=1), axis=1) <= 0)):
        raise ValueError("Invalid or duplicate product candidates")
    return catalog, [queries[i] for i in selected], gold[selected], candidates, identity


def content_ids(tokenizer, texts, budget):
    rows = []
    for start in range(0, len(texts), 512):
        rows.extend(tokenizer(texts[start:start + 512], add_special_tokens=False,
                              max_length=budget, truncation=True)["input_ids"])
    return rows


def document_windows(contents, max_length, chunk):
    """Return each product's contiguous windows and offsets into the flat list."""
    budget = max_length - 3
    windows, offsets = [], [0]
    for ids in contents:
        if chunk and len(ids) > budget:
            windows.extend(ids[start:start + budget] for start in range(0, len(ids), budget))
        else:
            windows.append(ids[:budget])
        offsets.append(len(windows))
    return windows, np.asarray(offsets)


@torch.inference_mode()
def encode(model, tokenizer, contents, limit, query, batch_size, dtype):
    """Apply the released query/document markers, mask expansion and punctuation mask."""
    marker = tokenizer.convert_tokens_to_ids("[unused0]" if query else "[unused1]")
    punctuation = [tokenizer.encode(symbol, add_special_tokens=False)[0] for symbol in string.punctuation]
    device = model.device
    ignored = torch.tensor([tokenizer.pad_token_id, *punctuation], device=device)
    storage_dtype = np.float16 if dtype == torch.float16 else np.float32
    vectors = np.zeros((len(contents), limit, model.linear.out_features), dtype=storage_dtype)
    mask = np.zeros((len(contents), limit), dtype=bool)
    order = sorted(range(len(contents)), key=lambda row: len(contents[row]))
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        ids = [[tokenizer.cls_token_id, marker, *contents[row][:limit - 3], tokenizer.sep_token_id]
               for row in rows]
        width = limit if query else max(map(len, ids))
        tokens = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(tokens)
        for i, row in enumerate(ids):
            tokens[i, :len(row)] = torch.tensor(row)
            attention[i, :len(row)] = 1
        tokens, attention = tokens.to(device), attention.to(device)
        if query:
            # MASK expansion participates in MaxSim but remains outside the attention mask.
            tokens.masked_fill_(attention == 0, tokenizer.mask_token_id)
            valid = torch.ones_like(tokens, dtype=torch.bool)
        else:
            valid = ~torch.isin(tokens, ignored)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            batch = model(tokens, attention)
        vectors[rows, :width] = batch.to(dtype).cpu().numpy()
        mask[rows, :width] = valid.cpu().numpy()
        if start // batch_size % 100 == 0 or start + len(rows) == len(contents):
            print(json.dumps({"stage": "encode_reviews" if query else "encode_documents",
                              "done": start + len(rows), "total": len(contents)}), flush=True)
    return vectors, mask


@torch.inference_mode()
def score_candidates(review_vectors, vectors, mask, offsets, rows, device, batch_size):
    lengths = [review_vectors.shape[1]] * 5
    query = torch.from_numpy(review_vectors.reshape(sum(lengths), -1)).to(device)
    counts = offsets[rows + 1] - offsets[rows]
    windows = np.concatenate([np.arange(offsets[row], offsets[row + 1]) for row in rows])
    owners = torch.as_tensor(np.repeat(np.arange(len(rows)), counts), device=device)
    by_product = torch.full((len(rows), 5), -torch.inf, device=device)
    for start in range(0, len(windows), batch_size):
        stop = start + batch_size
        indices = windows[start:stop]
        scores = maxsim_scores(query, lengths, torch.from_numpy(vectors[indices]).to(device),
                               torch.from_numpy(mask[indices]).to(device))
        # Each review may choose a different window. Review length is constant
        # within a condition, so using the mean gives the same order as the sum.
        by_product.scatter_reduce_(0, owners[start:stop, None].expand(-1, 5), scores,
                                   reduce="amax", include_self=True)
    return topm_scores(by_product.T.unsqueeze(0), [2])["top2"][0].cpu().numpy()


def evaluate(config, model, tokenizer, catalog, queries, gold, candidates, output, device, dtype):
    product_rows, lookup = np.unique(candidates, return_inverse=True)
    lookup = lookup.reshape(candidates.shape)
    texts = [product_text(catalog[row], config["product_fields"]) or "-" for row in product_rows]
    contents = content_ids(tokenizer, texts, config["document_content_budget"])
    review_lengths = {variant["query_length"] for variant in config["variants"].values()}
    review_contents = content_ids(tokenizer, query_texts(queries, "per_review"), max(review_lengths) - 3)
    review_vectors = {
        length: encode(model, tokenizer, review_contents, length, True, config["encode_batch"], dtype)[0]
        for length in sorted(review_lengths)
    }
    ranks, variants = {}, {}
    document_settings = {}
    for name, variant in config["variants"].items():
        key = (variant["document_length"], variant["chunk"])
        document_settings.setdefault(key, []).append((name, variant["query_length"]))
    for (doc_limit, chunk), conditions in document_settings.items():
        started = time.perf_counter()
        windows, offsets = document_windows(contents, doc_limit, chunk)
        print(json.dumps({"document_length": doc_limit, "chunk": chunk, "products": len(product_rows),
                          "windows": len(windows)}), flush=True)
        vectors, mask = encode(model, tokenizer, windows, doc_limit, False, config["encode_batch"], dtype)
        encode_seconds = time.perf_counter() - started
        for name, query_length in conditions:
            started = time.perf_counter()
            scores = np.empty(candidates.shape, dtype=np.float32)
            reviews = review_vectors[query_length]
            for i, rows in enumerate(lookup):
                scores[i] = score_candidates(reviews[5 * i:5 * (i + 1)], vectors, mask, offsets, rows,
                                             device, config["score_batch"])
                if (i + 1) % 20 == 0 or i + 1 == len(queries):
                    print(json.dumps({"variant": name, "stage": "score", "done": i + 1,
                                      "total": len(queries)}), flush=True)
            ranks[name] = candidate_ranks(scores, candidates, gold)
            variants[name] = {"metrics": rank_metrics(ranks[name], config["candidate_count"]),
                              "windows": len(windows), "document_encode_seconds": encode_seconds,
                              "score_seconds": time.perf_counter() - started}
            write_json(output / f"{name}.json", variants[name])
        del vectors, mask
    np.savez_compressed(output / "gold_ranks.npz", **ranks)
    comparisons = {
        f"{name}_vs_q128_d300": paired_comparison(values, ranks["q128_d300"], config["split"]["seed"],
                                                config["bootstrap_samples"])
        for name, values in ranks.items() if name != "q128_d300"
    }
    return variants, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/colbert_length_eval.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("check-data", "smoke", "pilot"), default="pilot")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/huggingface"))
    args = parser.parse_args()
    if args.mode != "check-data" and args.output is None:
        parser.error("--output is required for evaluation")
    config = read_json(resolve(args.config))
    catalog, queries, gold, candidates, identity = evaluation_data(
        config, 8 if args.mode == "smoke" else config["pilot_queries"],
    )
    hits = candidates == gold[:, None]
    reference = candidate_ranks(-np.broadcast_to(np.arange(candidates.shape[1]), candidates.shape),
                                candidates, gold)
    report = {
        "status": "verified", "mode": args.mode, "split": "inner_validation",
        "queries": len(queries), "catalog": len(catalog), "config": config,
        "input_data": identity, "bm25_candidate_recall": float(hits.any(axis=1).mean()),
        "bm25_metrics": rank_metrics(reference, config["candidate_count"]),
    }
    print(json.dumps({key: report[key] for key in ("queries", "catalog", "bm25_candidate_recall")}), flush=True)
    if args.mode == "check-data":
        return
    device = torch.device(args.device)
    dtype = torch.float32 if device.type == "cpu" else getattr(torch, config["precision"])
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    model, tokenizer = load_checkpoint(config, device, args.cache_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "query_ids.json", [row["query_id"] for row in queries])
    variants, comparisons = evaluate(config, model, tokenizer, catalog, queries, gold, candidates,
                                     args.output, device, dtype)
    report.update(status="complete", variants=variants, comparisons=comparisons, dtype=str(dtype),
                  device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
    write_json(args.output / "summary.json", report)
    print(args.output / "summary.json", flush=True)
