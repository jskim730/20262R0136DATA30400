"""Score the full catalog with ColBERTv2 and compare paired outer query ranks."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .colbert_length_eval import content_ids, encode, load_checkpoint
from .data_contract import current_data_identity
from .dense import exact_gold_ranks, paired_comparison, rank_metrics
from .dense_experiment import read_json, resolve, write_json
from .dense_topm import topm_scores
from .encoder_data import product_text, query_texts
from .zeroshot_biencoder import evaluation_inputs


def load_references(config, identity, query_ids, catalog_size):
    references = {}
    for name, folder in config["references"].items():
        path = resolve(folder)
        summary = read_json(path / "summary.json")
        recorded = summary["config"]
        if (
            summary["status"] != "complete" or summary["mode"] != "outer_development"
            or summary["queries"] != len(query_ids) or summary["catalog"] != catalog_size
            or summary["input_data"] != identity or read_json(path / "query_ids.json") != query_ids
            or recorded["split"] != config["split"] or recorded["product_fields"] != config["product_fields"]
            or summary["execution"].get("product_chunk_length") is not None
        ):
            raise ValueError(f"{name} used different evaluation inputs")
        with np.load(path / f"{name}_gold_ranks.npz", allow_pickle=False) as archive:
            ranks = archive["top2"]
        model = summary["models"][name]
        metrics = rank_metrics(ranks, catalog_size)
        if (ranks.shape != (len(query_ids),) or ranks.dtype != np.int32 or np.any(ranks > catalog_size)
                or metrics != model["metrics"]["top2"]):
            raise ValueError(f"{name} has inconsistent saved ranks")
        references[name] = (ranks, {
            "model_id": recorded["models"][name]["model_id"],
            "revision": model["resolved_model_revision"],
            "execution": summary["execution"],
            "metrics": metrics,
        })
    return references


@torch.inference_mode()
def score_block(reviews, products, mask):
    """[B,5,Q,D] x [C,L,D] -> [B,C], with each product scored once."""
    batch, review_count, length, dim = reviews.shape
    # A single matrix product keeps the catalog tiles contiguous in memory.
    similarities = products.flatten(0, 1) @ reviews.reshape(-1, dim).T
    similarities = similarities.view(len(products), products.shape[1], -1)
    similarities.masked_fill_(~mask.unsqueeze(-1), -torch.inf)
    per_token = similarities.amax(dim=1).view(len(products), batch, review_count, length)
    individual = per_token.float().mean(dim=-1).permute(1, 2, 0)
    return topm_scores(individual, [2])["top2"]


@torch.inference_mode()
def search(reviews, products, mask, gold, device, query_batch, document_batch):
    """Visit all products for each query batch, retaining only its scalar scores."""
    ranks = np.empty(len(gold), dtype=np.int32)
    started = time.perf_counter()
    for start in range(0, len(gold), query_batch):
        stop = min(start + query_batch, len(gold))
        block = torch.from_numpy(reviews[start:stop]).to(device)
        scores = torch.empty((len(block), len(products)), dtype=torch.float32, device=device)
        for left in range(0, len(products), document_batch):
            right = left + document_batch
            scores[:, left:right] = score_block(block, products[left:right], mask[left:right])
        ranks[start:stop] = exact_gold_ranks(scores.cpu().numpy(), gold[start:stop])
        if start == 0 or stop % (10 * query_batch) == 0 or stop == len(gold):
            print(json.dumps({"stage": "search", "done": stop, "total": len(gold),
                              "seconds": round(time.perf_counter() - started, 1)}), flush=True)
    return ranks


def run(config, catalog, queries, gold, references, identity, output, device, cache_dir, mode):
    output.mkdir(parents=True, exist_ok=False)
    query_ids = [row["query_id"] for row in queries]
    write_json(output / "query_ids.json", query_ids)
    dtype = torch.float32 if device.type == "cpu" else getattr(torch, config["precision"])
    report = {
        "status": "running", "mode": mode, "config": config, "input_data": identity,
        "queries": len(queries), "catalog": len(catalog), "dtype": str(dtype),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
    }
    write_json(output / "summary.json", report)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    model, tokenizer = load_checkpoint(config, device, cache_dir)
    report["load_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    limit = config["document_length"]
    documents = [product_text(row, config["product_fields"]) or "-" for row in catalog]
    contents = content_ids(tokenizer, documents, limit - 3)
    documents, doc_mask = encode(model, tokenizer, contents, limit, False, config["encode_batch"], dtype)
    del contents
    report["document_encode_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    limit = config["query_length"]
    contents = content_ids(tokenizer, query_texts(queries, "per_review"), limit - 3)
    reviews, _ = encode(model, tokenizer, contents, limit, True, config["encode_batch"], dtype)
    reviews = reviews.reshape(len(queries), 5, limit, reviews.shape[-1])
    del model, contents
    report["review_encode_seconds"] = time.perf_counter() - started
    products = torch.from_numpy(documents).to(device)
    mask = torch.from_numpy(doc_mask).to(device)
    del documents, doc_mask
    write_json(output / "summary.json", report)

    started = time.perf_counter()
    ranks = search(reviews, products, mask, gold, device, config["query_batch"], config["document_batch"])
    report["search_seconds"] = time.perf_counter() - started
    report["peak_cuda_allocated_bytes"] = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    metrics = rank_metrics(ranks, len(catalog))
    report.update(status="complete", metrics=metrics, comparisons={})
    for name, (previous, reference) in references.items():
        report["comparisons"][name] = {
            "reference": reference,
            **paired_comparison(ranks, previous, config["split"]["seed"], config["bootstrap_samples"]),
            "delta_recall@100": metrics["recall@100"] - reference["metrics"]["recall@100"],
        }
    np.savez_compressed(output / "colbert_gold_ranks.npz", top2=ranks)
    write_json(output / "summary.json", report)
    print(json.dumps({"stage": "complete", "metrics": metrics}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/colbert_outer_eval.json"))
    parser.add_argument("--mode", choices=("check-data", "smoke", "full"), default="full")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/huggingface"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode != "check-data" and args.output is None:
        parser.error("--output is required for evaluation")
    config = read_json(resolve(args.config))
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if args.mode != "check-data" and device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    catalog, queries, gold = evaluation_inputs(config["split"], smoke=args.mode == "smoke")
    identity = current_data_identity()
    references = {} if args.mode == "smoke" else load_references(
        config, identity, [row["query_id"] for row in queries], len(catalog))
    print(json.dumps({"queries": len(queries), "catalog": len(catalog),
                      "references_verified": list(references)}), flush=True)
    if args.mode != "check-data":
        run(config, catalog, queries, gold, references, identity, resolve(args.output), device, args.cache_dir,
            "smoke" if args.mode == "smoke" else "outer_development")
