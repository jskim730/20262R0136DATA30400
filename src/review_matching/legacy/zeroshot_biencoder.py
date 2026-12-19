"""Frozen bi-encoder comparison with exact full-catalog retrieval."""

import argparse
import csv
from datetime import datetime, timezone
from itertools import combinations
import json
import os
from pathlib import Path
import re
import time
from uuid import uuid4

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .biencoder_chunks import prepare_catalog_chunks
from .data_contract import current_data_identity
from .dense import exact_gold_ranks, paired_comparison, rank_metrics
from .dense_topm import topm_scores
from .encoder_data import product_text, query_texts
from .encoder_experiment import runtime_info, write_json
from .encoder_gpu import GPUEncodingConfig, encode_prepared, prepare_texts
from .encoding import EncoderConfig, TextEncoder
from .ltr_data import make_splits
from .paths import PROJECT_ROOT, project_path
from .processed_data import ProcessedSource


def evaluation_inputs(split, smoke=False):
    source = ProcessedSource()
    catalog, _ = source("catalog")
    queries, _ = source("train_gold")
    positions = {row["item_id"]: i for i, row in enumerate(catalog)}
    gold = np.asarray([positions[row["item_id"]] for row in queries], dtype=np.int64)
    outer = make_splits(gold, split["folds"], split["validation_fraction"], split["seed"])
    selected = np.asarray(outer[split["fold"]]["test"], dtype=np.int64)
    if smoke:
        selected = selected[:8]
        # A small closed catalog exercises real labels and all scoring paths.
        keep = np.union1d(np.arange(min(128, len(catalog))), gold[selected])
        catalog = [catalog[i] for i in keep]
        return catalog, [queries[i] for i in selected], np.searchsorted(keep, gold[selected])
    return catalog, [queries[i] for i in selected], gold[selected]


def load_encoder(model, config, device, dtype, batch_size, cache_dir, *, local_files_only=False):
    settings = EncoderConfig(
        model_id=model["model_id"], revision=model["revision"], pooling=model["pooling"],
        normalize=model["normalize"], query_prefix=model.get("query_prefix", ""),
        passage_prefix=model.get("passage_prefix", ""),
        max_length=config["max_length"], product_fields=tuple(config["product_fields"]),
        device=device, dtype=dtype, batch_size=batch_size,
    )
    hub = {"cache_dir": cache_dir, "trust_remote_code": False, "local_files_only": local_files_only}
    architecture = AutoConfig.from_pretrained(settings.model_id, revision=settings.revision, **hub)
    revision = architecture._commit_hash or settings.revision
    if architecture.model_type != "bert":
        raise ValueError("Expected the released BERT bi-encoder architecture")
    tokenizer_id = model.get("tokenizer_id", settings.model_id)
    tokenizer_revision = model.get("tokenizer_revision", revision)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, revision=tokenizer_revision, **hub)
    backbone, info = AutoModel.from_pretrained(
        settings.model_id, config=architecture, revision=revision, **hub,
        add_pooling_layer=False, use_safetensors=model["use_safetensors"], weights_only=True,
        dtype=getattr(torch, dtype), output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Checkpoint did not initialize the complete BERT backbone")
    return TextEncoder(backbone, tokenizer, settings, revision).to(device).eval()


def encode_texts(encoder, texts, text_pairs=None, *, prefix=""):
    options = GPUEncodingConfig()
    tokens, lengths = prepare_texts(
        encoder.tokenizer, texts, prefix, encoder.settings.max_length, options.tokenize_batch_size,
        text_pairs=text_pairs,
    )
    return encode_features(encoder, tokens, lengths)


def encode_features(encoder, tokens, lengths):
    settings = encoder.settings
    bounds = tuple(sorted({min(size, settings.max_length) for size in (64, 128, 256, 512)}
                          | {settings.max_length}))
    options = GPUEncodingConfig(length_buckets=bounds)
    schedule = {str(bound): {"batch_size": settings.batch_size} for bound in bounds}
    vectors = np.empty((len(lengths), encoder.backbone.config.hidden_size), dtype=np.float32)
    stats = encode_prepared(encoder, tokens, lengths, options, schedule, vectors)
    stats["batch_sizes_by_length"] = {bound: profile["batch_size"] for bound, profile in schedule.items()}
    return vectors, stats


def encode_catalog(encoder, catalog, pair_title):
    fields = encoder.settings.product_fields
    prefix = encoder.settings.passage_prefix
    if pair_title:
        if "title" not in fields:
            raise ValueError("Title-pair encoding requires the title field")
        titles = [row["title"].strip() or "-" for row in catalog]
        body_fields = tuple(field for field in fields if field != "title")
        bodies = [product_text(row, body_fields) for row in catalog]
        return encode_texts(encoder, titles, text_pairs=bodies, prefix=prefix)
    return encode_texts(encoder, [product_text(row, fields) or "-" for row in catalog], prefix=prefix)


@torch.inference_mode()
def score_catalog(products, reviews, gold, counts, batch_size, device, *, owners=None):
    """[W,D] and [Q,5,D] -> exact gold ranks after window max then review Top-m."""
    catalog = torch.from_numpy(products).to(device)
    product_count = len(products)
    if owners is not None:
        product_count = int(owners[-1]) + 1
        owners = torch.from_numpy(owners).to(device)
    ranks = {f"top{m}": np.empty(len(gold), dtype=np.int32) for m in counts}
    for start in range(0, len(gold), batch_size):
        stop = min(start + batch_size, len(gold))
        block = torch.from_numpy(reviews[start:stop]).to(device)
        # The same five review scores are used for both aggregations.
        scores = block.flatten(0, 1) @ catalog.T
        if owners is not None:
            # [B*5,W] -> [B*5,C]; each review can match a different window.
            index = owners.expand(len(scores), -1)
            by_product = scores.new_full((len(scores), product_count), -torch.inf)
            scores = by_product.scatter_reduce_(1, index, scores, reduce="amax")
        scores = scores.view(len(block), 5, product_count)
        for name, aggregate in topm_scores(scores, counts).items():
            ranks[name][start:stop] = exact_gold_ranks(aggregate.cpu().numpy(), gold[start:stop])
    return ranks


def evaluate_model(model, config, args, catalog, queries, gold):
    started = time.perf_counter()
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
    encoder = load_encoder(model, config, args.device, args.dtype, args.batch_size, args.cache_dir)
    load_seconds = time.perf_counter() - started
    print(json.dumps({"stage": "encode_catalog", "rows": len(catalog)}), flush=True)
    owners = None
    if args.product_chunk_length is None:
        products, catalog_stats = encode_catalog(encoder, catalog, model["pair_title"])
    else:
        options = GPUEncodingConfig()
        tokens, lengths, owners, catalog_stats = prepare_catalog_chunks(
            encoder.tokenizer, catalog, encoder.settings.product_fields, model["pair_title"],
            encoder.settings.max_length, args.product_chunk_length, options.tokenize_batch_size,
        )
        print(json.dumps({"stage": "catalog_chunks", **catalog_stats}), flush=True)
        products, encoding_stats = encode_features(encoder, tokens, lengths)
        catalog_stats["encoding"] = encoding_stats
        del tokens
    print(json.dumps({"stage": "encode_reviews", "rows": len(queries) * 5}), flush=True)
    reviews, review_stats = encode_texts(
        encoder, query_texts(queries, "per_review"), prefix=encoder.settings.query_prefix,
    )
    reviews = reviews.reshape(len(queries), 5, products.shape[1])
    revision = encoder.resolved_revision
    del encoder
    encoded = time.perf_counter()
    print(json.dumps({"stage": "search", "queries": len(queries), "catalog": len(catalog)}), flush=True)
    ranks = score_catalog(products, reviews, gold, config["review_counts"], args.search_batch_size,
                          args.device, owners=owners)
    return ranks, {
        "resolved_model_revision": revision, "embedding_dimension": products.shape[1],
        "load_seconds": load_seconds, "encode_seconds": encoded - started - load_seconds,
        "search_seconds": time.perf_counter() - encoded,
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else None),
        "token_stats": {"catalog": catalog_stats, "reviews": review_stats},
        "metrics": {method: rank_metrics(values, len(catalog)) for method, values in ranks.items()},
    }


def load_baseline(path, config, args, data_identity, query_ids, catalog_size):
    folder = PROJECT_ROOT / path
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    reference_ids = json.loads((folder / "query_ids.json").read_text(encoding="utf-8"))
    if (report["status"] != "complete" or report["mode"] != "outer_development"
            or report["execution"].get("product_chunk_length") is not None
            or report["input_data"] != data_identity or report["catalog"] != catalog_size
            or report["execution"]["dtype"] != args.dtype or reference_ids != query_ids
            or report["config"] != config or not set(args.models) <= report["models"].keys()):
        raise ValueError("Baseline must match inputs, model configuration, precision, and query order")
    baseline = {}
    for name in args.models:
        with np.load(folder / f"{name}_gold_ranks.npz", allow_pickle=False) as arrays:
            ranks = arrays["top2"]
        previous = report["models"][name]
        if (ranks.shape != (len(query_ids),) or ranks.dtype != np.int32
                or np.any(ranks > catalog_size)
                or rank_metrics(ranks, catalog_size) != previous["metrics"]["top2"]):
            raise ValueError(f"Inconsistent baseline ranks for {name}")
        baseline[name] = (ranks, previous)
    return baseline


def run(config, args, catalog, queries, gold):
    torch.manual_seed(config["split"]["seed"])
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    run_id = args.run_id or ("zeroshot_biencoder_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                             + "_" + uuid4().hex[:8])
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Run ID may contain only letters, digits, underscores, and hyphens")
    query_ids = [row["query_id"] for row in queries]
    data_identity = current_data_identity()
    baseline = {} if args.baseline_run is None else load_baseline(
        args.baseline_run, config, args, data_identity, query_ids, len(catalog))
    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "query_ids.json", query_ids)
    report = {
        "status": "running", "mode": "smoke" if args.smoke else "outer_development",
        "queries": len(queries), "catalog": len(catalog), "config": config, "models": {},
        "input_data": data_identity,
        "execution": {"models": args.models, "device": args.device, "dtype": args.dtype,
                      "batch_size": args.batch_size, "search_batch_size": args.search_batch_size,
                      "cpu_threads": args.cpu_threads,
                      "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None},
        "runtime": runtime_info(),
    }
    if args.product_chunk_length is not None:
        report["execution"]["product_chunk_length"] = args.product_chunk_length
    if baseline:
        report["baseline_run"] = str(args.baseline_run)
    write_json(output / "summary.json", report)
    all_ranks = {}
    for name in args.models:
        print(json.dumps({"stage": "load_model", "model": name, "run": str(output)}), flush=True)
        ranks, model_report = evaluate_model(config["models"][name], config, args, catalog, queries, gold)
        if name in baseline:
            previous_ranks, previous = baseline[name]
            if model_report["resolved_model_revision"] != previous["resolved_model_revision"]:
                raise ValueError(f"Resolved checkpoint differs from baseline for {name}")
            before = previous["metrics"]["top2"]
            after = model_report["metrics"]["top2"]
            model_report["top2_vs_baseline"] = {
                "baseline_metrics": before,
                **paired_comparison(ranks["top2"], previous_ranks, config["split"]["seed"],
                                    config["bootstrap_samples"]),
                "delta_recall@100": after["recall@100"] - before["recall@100"],
            }
        all_ranks[name] = ranks
        np.savez_compressed(output / f"{name}_gold_ranks.npz", **ranks)
        report["models"][name] = model_report
        write_json(output / "summary.json", report)
        print(json.dumps({"stage": "model_complete", "model": name, "metrics": model_report["metrics"]}), flush=True)
    report["top2_paired_recall@10"] = {
        f"{model}_vs_{reference}": paired_comparison(
            all_ranks[model]["top2"], all_ranks[reference]["top2"],
            config["split"]["seed"], config["bootstrap_samples"])
        for reference, model in combinations(args.models, 2)
    }
    rows = [
        {"model": model, "aggregation": method, **metrics}
        for model, model_report in report["models"].items()
        for method, metrics in model_report["metrics"].items()
    ]
    rows.sort(key=lambda row: (row["aggregation"], -row["recall@10"], -row["recall@100"]))
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report["status"] = "complete"
    write_json(output / "summary.json", report)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/zeroshot_biencoder.json"))
    parser.add_argument("--models", nargs="+", help="Model aliases from config, defaults to all configured models")
    parser.add_argument("--smoke", action="store_true", help="Eight queries and a small catalog for runtime checks")
    parser.add_argument("--check-data", action="store_true", help="Verify inputs and split without loading weights")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--search-batch-size", type=int, default=16)
    parser.add_argument("--product-chunk-length", type=int,
                        help="Split baseline-visible product tokens into shorter nonoverlapping windows")
    parser.add_argument("--baseline-run", type=Path, help="Completed unchunked run for paired Top-2 metrics")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/huggingface"))
    parser.add_argument("--run-id")
    args = parser.parse_args()
    config = json.loads((PROJECT_ROOT / args.config).read_text(encoding="utf-8-sig"))
    args.cache_dir = str(PROJECT_ROOT / args.cache_dir)
    args.models = args.models or list(config["models"])
    if len(set(args.models)) != len(args.models) or set(args.models) - config["models"].keys():
        parser.error("--models must contain distinct aliases from the configuration")
    if min(args.batch_size, args.search_batch_size, args.cpu_threads) < 1:
        parser.error("Batch sizes and CPU thread count must be positive")
    counts = config["review_counts"]
    if (any(type(count) is not int or not 1 <= count <= 5 for count in counts)
            or len(set(counts)) != len(counts) or not {2, 3} <= set(counts)):
        parser.error("Review counts must be unique integers from 1 to 5 and include 2 and 3")
    if config["max_length"] < 8 or config["max_length"] % 8:
        parser.error("Maximum length must be a positive multiple of eight")
    chunk_length = args.product_chunk_length
    if chunk_length is not None and (
            not 8 <= chunk_length <= config["max_length"] or chunk_length % 8):
        parser.error("Product chunk length must be a multiple of eight within the baseline token budget")
    if chunk_length is not None and any(config["models"][name].get("passage_prefix") for name in args.models):
        parser.error("Product chunking does not support models with a passage prefix")
    if args.baseline_run is not None and (args.smoke or chunk_length is None):
        parser.error("--baseline-run applies to full chunked evaluation")
    if not 0 <= config["split"]["fold"] < config["split"]["folds"]:
        parser.error("Split fold is out of range")
    if not args.check_data:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            parser.error("CUDA is unavailable in the active PyTorch environment")
        if args.device == "cpu" and args.dtype != "float32":
            parser.error("Use float32 for CPU inference")
    catalog, queries, gold = evaluation_inputs(config["split"], args.smoke)
    if args.check_data:
        print(json.dumps({"status": "verified", "catalog": len(catalog), "queries": len(queries),
                          "split": config["split"], "smoke": args.smoke}))
        return
    # Use published files from the resolved revision, including legacy .bin weights.
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    run(config, args, catalog, queries, gold)
