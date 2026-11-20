"""Evaluate frozen rerankers or generate Kaggle submissions from a verified candidate pool."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .contriever_maxsim_data import fingerprint
from .dense import paired_comparison, rank_metrics
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .dense_submission import write_submission
from .encoder_data import file_sha256, product_text, query_texts
from .maxsim_experiment import atomic_npz
from .processed_data import ProcessedSource
from .review_memory import verify_originals


def load_candidates(config, limit, top_k, *, mode="evaluate", candidate_run=None):
    stage1 = read_json(resolve(config["stage1_config"]))
    folder = resolve(candidate_run or config["candidate_run"])
    summary = read_json(folder / "summary.json")
    submit = mode == "submit"
    if (summary["status"] != "complete" or summary["mode"] != ("retrieve" if submit else "evaluate")
            or (summary["smoke"] and (not submit or not limit))):
        raise ValueError("Use a complete candidate pool for this mode; a smoke pool requires --limit")
    files = ("candidates.npz", "query_ids.json", "catalog_ids.json")
    hashes = {name: summary["artifact_sha256"][name] for name in files}
    check_hashes(folder, hashes)
    source = ProcessedSource(stage1["data_dir"], stage1["data_manifest_sha256"])
    catalog, catalog_hash = source("catalog")
    dataset = "test_queries" if submit else "train_gold"
    queries, query_hash = source(dataset)
    if summary["smoke"]:
        catalog, queries = catalog[:summary["catalog"]], queries[:summary["queries"]]
    catalog_ids = [row["item_id"] for row in catalog]
    by_query = {row["query_id"]: row for row in queries}
    query_ids = read_json(folder / "query_ids.json")
    if (summary["inputs"]["catalog_sha256"] != catalog_hash
            or summary["inputs"][f"{dataset}_sha256"] != query_hash
            or read_json(folder / "catalog_ids.json") != catalog_ids
            or len(set(query_ids)) != len(query_ids) or not set(query_ids) <= by_query.keys()
            or (submit and query_ids != list(by_query))):
        raise ValueError("Candidate provenance differs from the processed inputs")
    with np.load(folder / "candidates.npz", allow_pickle=False) as archive:
        rows = archive["top_indices"]
    expected = (summary["queries"], summary["candidates_per_query"])
    if (rows.shape != expected or len(rows) != len(query_ids) or rows.dtype.kind not in "iu"
            or np.any((rows < 0) | (rows >= len(catalog)))
            or np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0)
            or not 10 <= top_k <= rows.shape[1] or (limit and limit > len(rows))):
        raise ValueError("Invalid candidate rows, Top-K, or query count")
    if limit:
        selected = np.sort(np.random.default_rng(config["seed"]).choice(len(rows), limit, replace=False))
        query_ids = [query_ids[i] for i in selected]
        rows = rows[selected]
    queries = [by_query[key] for key in query_ids]
    gold = None
    if not submit:
        by_product = {item: i for i, item in enumerate(catalog_ids)}
        gold = np.array([by_product[row["item_id"]] for row in queries])
    rows = rows[:, :top_k]
    texts = query_texts(queries, "concat")
    products = {int(i): product_text(catalog[i], stage1["product_fields"]) for i in np.unique(rows)}
    return query_ids, texts, products, rows, gold, hashes, catalog_ids


def gold_ranks(rows, gold):
    matches = rows == gold[:, None]
    return np.where(matches.any(axis=1), matches.argmax(axis=1) + 1, np.iinfo(np.int32).max)


def text_lengths(tokenizer, texts):
    lengths = []
    for start in range(0, len(texts), 256):
        encoded = tokenizer(texts[start:start + 256], add_special_tokens=False,
                            truncation=False, verbose=False, return_length=True)
        lengths.extend(encoded["length"])
    return np.asarray(lengths, dtype=np.int32)


def score_block(model, tokenizer, queries, documents, max_length, batch_size, device):
    encoded = tokenizer(queries, documents, truncation="longest_first", max_length=max_length)
    lengths = [len(ids) for ids in encoded["input_ids"]]
    scores = np.empty(len(queries), dtype=np.float32)
    order = np.argsort(lengths, kind="stable")
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            selected = order[start:start + batch_size]
            features = [{key: values[i] for key, values in encoded.items()} for i in selected]
            batch = tokenizer.pad(features, padding=True, return_tensors="pt").to(device)
            logits = model(**batch).logits
            if logits.shape != (len(selected), 1):
                raise ValueError("Reranker must emit one logit per query-product pair")
            scores[selected] = logits[:, 0].float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Reranker returned a nonfinite score")
    return scores


def load_reranker(snapshot, dtype, device):
    model = AutoModelForSequenceClassification.from_pretrained(
        snapshot, local_files_only=True, dtype=dtype)
    if (model.config.model_type == "modernbert" and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] < 7):
        # ModernBERT can select Triton even when the CUDA device predates Volta.
        model.config.reference_compile = False
    return model.to(device).eval()


def score_model(spec, config, args, device, dtype, texts, products, rows, path, identity):
    n, k = rows.shape
    scores = np.full((n, k), np.nan, dtype=np.float32)
    done = 0
    seconds = 0.0
    peak_bytes = 0
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            scores, done = saved["scores"], int(saved["completed"].item())
            seconds = float(saved["seconds"].item())
            peak_bytes = int(saved["peak_bytes"].item())
            truncated = int(saved["truncated"].item())
            if (saved["identity"].item() != identity or scores.shape != (n, k)
                    or not 0 <= done <= n or not np.isfinite(scores[:done]).all()):
                raise ValueError("Existing scores do not match this run")
        if done == n:
            return scores, seconds, truncated, peak_bytes

    snapshot = snapshot_download(
        spec["id"], revision=spec["revision"], cache_dir=str(resolve(config["cache_dir"])),
        local_files_only=args.offline,
        allow_patterns=["*.json", "vocab.txt", "model.safetensors", "pytorch_model.bin"],
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    max_length = spec["max_length"]
    if max_length > tokenizer.model_max_length:
        raise ValueError("Configured pair length exceeds the tokenizer limit")
    # Raw pair length is the sum of independently encoded segments and pair special tokens.
    q_len = text_lengths(tokenizer, texts)
    product_rows = np.array(list(products))
    d_len = text_lengths(tokenizer, list(products.values()))
    doc_lengths = d_len[np.searchsorted(product_rows, rows)]
    truncated = int((q_len[:, None] + doc_lengths + tokenizer.num_special_tokens_to_add(pair=True)
                     > max_length).sum())
    model = load_reranker(snapshot, dtype, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"{spec['id']} scoring {n * k:,} pairs at max_length={max_length}", flush=True)
    for start in range(done, n, args.query_block):
        end = min(start + args.query_block, n)
        started = perf_counter()
        pair_queries = [text for text in texts[start:end] for _ in range(k)]
        pair_documents = [products[i] for i in rows[start:end].ravel()]
        scores[start:end] = score_block(model, tokenizer, pair_queries, pair_documents,
                                        max_length, args.batch_size, device).reshape(end - start, k)
        seconds += perf_counter() - started
        if device.type == "cuda":
            peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(device))
        atomic_npz(path, identity=identity, completed=end, scores=scores, seconds=seconds,
                   truncated=truncated, peak_bytes=peak_bytes)
        print(f"{spec['id']} {end}/{n} queries, {seconds:.1f}s scoring", flush=True)
    return scores, seconds, truncated, peak_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("evaluate", "submit"), default="evaluate")
    parser.add_argument("--candidate-run", help="Verified test candidate folder required in submit mode")
    parser.add_argument("--config", default="configs/reranker_zero_shot.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0, help="Seeded subset size (0 = all validation queries)")
    parser.add_argument("--top-k", type=int, help="Candidates per query (default: evaluate 100, submit 30)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--query-block", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    submit = args.mode == "submit"
    if submit and not args.candidate_run:
        parser.error("--mode submit requires --candidate-run")
    if args.top_k is None:
        args.top_k = 30 if submit else 100
    if (args.limit < 0 or min(args.batch_size, args.query_block, args.cpu_threads) < 1
            or (args.device == "cpu" and args.precision == "float16")):
        parser.error("Invalid query or batch settings, or unsupported CPU float16")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Set --device cpu for a small local pilot.")
    config = read_json(resolve(args.config))
    device, dtype = torch.device(args.device), getattr(torch, args.precision)
    torch.set_num_threads(args.cpu_threads)
    originals = verify_originals()
    candidate_run = args.candidate_run or config["candidate_run"]
    query_ids, texts, products, rows, gold, hashes, catalog_ids = load_candidates(
        config, args.limit, args.top_k, mode=args.mode, candidate_run=candidate_run)
    output = resolve(args.output)
    output.mkdir(parents=True, exist_ok=args.resume)
    result = {
        "status": "in_progress", "mode": args.mode, "queries": len(query_ids),
        "candidate_depth": args.top_k, "candidate_pool": candidate_run,
        "candidate_artifact_sha256": hashes,
        "query_selection": {"limit": args.limit, "seed": config["seed"]},
        "runtime": {"device": args.device, "precision": args.precision, "torch": str(torch.__version__),
                    "transformers": transformers.__version__, "batch_size": args.batch_size,
                    "query_block": args.query_block, "cpu_threads": args.cpu_threads,
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "originals_verified": originals, "models": {},
    }
    if not submit:
        baseline = gold_ranks(rows, gold)
        result["baseline"] = rank_metrics(baseline, args.top_k)
        result["candidate_recall"] = float((baseline <= args.top_k).mean())
    identity = fingerprint([config, args.mode, hashes, result["runtime"], args.top_k, query_ids,
                            file_sha256(Path(__file__))])
    selection = output / "query_ids.json"
    if selection.exists() and read_json(selection) != query_ids:
        raise ValueError("Output directory already contains another query selection")
    write_json(selection, query_ids)
    report_path = output / ("summary.json" if submit else "metrics.json")
    for name, spec in config["models"].items():
        scores, seconds, truncated, peak_bytes = score_model(
            spec, config, args, device, dtype, texts, products, rows, output / f"{name}.npz", identity)
        order = np.argsort(-scores, axis=1, kind="stable")
        ranked = np.take_along_axis(rows, order, axis=1)
        model_result = {
            **spec,
            "pairs": scores.size, "truncated_pairs": truncated, "scoring_seconds": seconds,
            "pairs_per_second": scores.size / seconds, "peak_cuda_bytes": peak_bytes,
        }
        if submit:
            suffix = "preview" if args.limit else "submission"
            destination = output / f"{name}_zero_shot_{suffix}.csv"
            temporary = destination.with_suffix(".tmp")
            temporary.unlink(missing_ok=True)
            validation = write_submission(temporary, query_ids, catalog_ids, ranked[:, :10])
            temporary.replace(destination)
            model_result.update(csv=destination.name, sha256=file_sha256(destination), validation=validation)
            print(f"{name} CSV verified: {destination} ({len(query_ids):,} rows)", flush=True)
        else:
            ranks = gold_ranks(ranked, gold)
            model_result.update(rank_metrics(ranks, args.top_k))
            model_result["vs_baseline"] = paired_comparison(
                ranks, baseline, config["seed"], config["bootstrap_samples"])
            print(f"{name} Recall@10={model_result['recall@10']:.4f}, "
                  f"MRR@10={model_result['mrr@10']:.4f}", flush=True)
        result["models"][name] = model_result
        write_json(report_path, result)
    result["status"] = "complete"
    write_json(report_path, result)
