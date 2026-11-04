"""Manifest-verified BM25 retrieval, labeled diagnostics, and test CSV generation."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import time
import uuid

import numpy as np

from .bm25 import BM25Config, BM25Index, review_query
from .encoder_data import file_sha256, load_source
from .paths import PROJECT_ROOT, load_project_config, project_path
from .processed_data import ProcessedSource
from .data_contract import data_configuration


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def recall_metrics(predictions, gold_positions):
    if predictions.ndim != 2 or len(predictions) != len(gold_positions) or not len(predictions):
        raise ValueError("Invalid predictions/gold shapes")
    matches = predictions == np.asarray(gold_positions)[:, None]
    result = {f"recall@{k}": float(matches[:, :k].any(axis=1).mean())
              for k in sorted({1, 5, 10, predictions.shape[1]}) if k <= predictions.shape[1]}
    top10 = matches[:, :10]
    result["mrr@10"] = float(np.where(top10.any(axis=1), 1 / (top10.argmax(axis=1) + 1), 0).mean())
    result["hits@10"] = int(top10.any(axis=1).sum())
    result["queries"] = len(predictions)
    return result


def validate_submission(path, query_ids, catalog_ids):
    expected_header = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
    allowed = set(catalog_ids)
    count = 0
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != expected_header:
            raise ValueError("Invalid submission header")
        for count, row in enumerate(reader, start=1):
            if count > len(query_ids) or len(row) != 11 or row[0] != query_ids[count - 1]:
                raise ValueError("Invalid submission row count, columns, or query order")
            if len(set(row[1:])) != 10 or not set(row[1:]) <= allowed:
                raise ValueError("Submission must contain 10 unique catalog IDs")
    if count != len(query_ids):
        raise ValueError("Missing submission queries")
    return {"rows": count, "columns": 11, "query_order_verified": True,
            "unique_catalog_ids_per_row": 10}


def runtime_info():
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, timeout=10)
        commit = result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        commit = None
    names = ["src/review_matching/bm25.py", "src/review_matching/bm25_experiment.py",
             "src/review_matching/encoder_data.py", "src/review_matching/paths.py",
             "scripts/bm25.py"]
    names += [p.relative_to(PROJECT_ROOT).as_posix()
              for p in (PROJECT_ROOT / "src/review_matching").glob("bm25_tuning.py")]
    names += ["src/review_matching/processed_data.py", "src/review_matching/preprocessing.py",
              "src/review_matching/data_contract.py"]
    return {"python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "git_commit": commit, "device": "cpu",
            "code_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in names}}


def select_query_rows(rows, query_ids):
    if not isinstance(query_ids, list) or not query_ids or any(not isinstance(q, str) for q in query_ids):
        raise ValueError("query_ids must be a nonempty list of strings")
    requested = set(query_ids)
    if len(requested) != len(query_ids) or not requested <= {r["query_id"] for r in rows}:
        raise ValueError("Duplicate or unknown query IDs")
    # Source order is retained even if the supplied ID list has another order.
    return [row for row in rows if row["query_id"] in requested]


def run_bm25(config, datasets=("train_gold", "test_queries"), limit=32, run_id=None,
             query_ids=None, run_context=None, processed_dir=None, processed_manifest_sha256=None):
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - {"train_gold", "test_queries"}:
        raise ValueError("Choose unique train_gold/test_queries datasets")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be positive or None")
    if query_ids is not None and (limit is not None or tuple(datasets) != ("train_gold",)):
        raise ValueError("Query ID selection requires train_gold only and limit=None")
    if (processed_dir is None) != (processed_manifest_sha256 is None):
        raise ValueError("Processed inputs require both a directory and a pinned manifest SHA-256")
    source = load_source if processed_dir is None else ProcessedSource(processed_dir, processed_manifest_sha256)
    requested_query_ids = query_ids
    if run_id is None:
        run_id = "bm25_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("Invalid run_id")
    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "run_id": run_id, "seed": load_project_config()["seed"],
              "randomness": "none; score ties use original catalog order",
              "scope": "catalog-only BM25; labels used for development evaluation, not index fitting",
              "evaluation": "all labeled queries, not a held-out estimate for future tuned methods",
              "limit_queries_per_dataset": limit, "config": config.to_dict(), "datasets": {},
              "source_manifest_sha256": file_sha256(PROJECT_ROOT / "data/source_manifest.json"),
              "run_context": run_context or {}, "query_id_selection": query_ids is not None}
    if processed_dir is not None:
        report["input_condition"] = "processed"
        report["processed_data"] = source.provenance
        write_json(output / "processed_manifest.json", source.manifest)
    else:
        report["input_condition"] = "processed"
        report["input_data"] = data_configuration()
    if query_ids is not None:
        write_json(output / "selected_query_ids.json", query_ids)
    write_json(output / "config.json", config.to_dict())
    write_json(output / "runtime.json", runtime_info())
    write_json(output / "summary.json", report)
    started = time.perf_counter()
    try:
        catalog, digest = source("catalog")
        if config.top_k > len(catalog):
            raise ValueError("top_k exceeds full catalog size")
        report["catalog_source_sha256"] = digest
        tick = time.perf_counter()
        index = BM25Index(catalog, config)
        report["index"] = index.statistics()
        report["index"]["build_seconds"] = time.perf_counter() - tick
        write_json(output / "catalog_ids.json", index.item_ids)
        item_positions = {item_id: i for i, item_id in enumerate(index.item_ids)}
        del catalog
        print(json.dumps({"stage": "index", **report["index"]}), flush=True)
        for dataset in datasets:
            rows, digest = source(dataset)
            total = len(rows)
            if requested_query_ids is not None:
                rows = select_query_rows(rows, requested_query_ids)
            elif limit is not None:
                rows = rows[:limit]
            gold = None
            if dataset == "train_gold":
                if any(row.get("item_id") not in item_positions for row in rows):
                    raise ValueError("Labeled item_id is missing from catalog")
                gold = [item_positions[row["item_id"]] for row in rows]
            folder = output / dataset
            folder.mkdir()
            query_ids = [row["query_id"] for row in rows]
            write_json(folder / "query_ids.json", query_ids)
            # Persist [N_queries, top_k] candidates for later overlap/reranker analysis.
            positions = np.empty((len(rows), config.top_k), dtype=np.int32)
            scores = np.empty((len(rows), config.top_k), dtype=np.float64)
            tokens = matched_tokens = no_match = 0
            tick = time.perf_counter()
            for i, row in enumerate(rows):
                positions[i], scores[i], stats = index.search(
                    review_query(row, config.review_separator), config.top_k,
                    review_texts=[r["text"] for r in row["reviews"]])
                tokens += stats["tokens"]
                matched_tokens += stats["matched_tokens"]
                no_match += int(stats["matched_tokens"] == 0)
                if (i + 1) % 1000 == 0:
                    print(json.dumps({"dataset": dataset, "completed": i + 1, "total": len(rows),
                                      "seconds": round(time.perf_counter() - tick, 2)}), flush=True)
            elapsed = time.perf_counter() - tick
            np.save(folder / "top_indices.npy", positions, allow_pickle=False)
            np.save(folder / "top_scores.npy", scores, allow_pickle=False)
            detail = {"source_sha256": digest, "total_source_rows": total, "retrieved_rows": len(rows),
                      "candidate_shape": list(positions.shape), "seconds": elapsed,
                      "queries_per_second": len(rows) / elapsed, "query_tokens": tokens,
                      "matched_query_tokens": matched_tokens, "queries_without_matching_tokens": no_match}
            if gold is not None:
                detail["metrics"] = recall_metrics(positions, gold)
                with (folder / "per_query.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["query_id", "item_id", "rank_within_saved_candidates", "hit_at_10"])
                    for query_id, truth, predicted in zip(query_ids, gold, positions):
                        ranks = np.flatnonzero(predicted == truth)
                        rank = int(ranks[0] + 1) if len(ranks) else None
                        writer.writerow([query_id, index.item_ids[truth], rank, int(rank is not None and rank <= 10)])
            else:
                filename = "bm25_submission.csv" if limit is None else "test_top10_preview.csv"
                csv_path = output / filename
                with csv_path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
                    for query_id, predicted in zip(query_ids, positions):
                        writer.writerow([query_id] + [index.item_ids[i] for i in predicted[:10]])
                detail["csv"] = filename
                detail["csv_validation"] = validate_submission(csv_path, query_ids, index.item_ids)
                detail["kaggle_score"] = None
            report["datasets"][dataset] = detail
            write_json(output / "summary.json", report)
            print(json.dumps({"dataset": dataset, **detail}), flush=True)
        report["status"] = "complete"
        report["seconds"] = time.perf_counter() - started
        report["artifact_sha256"] = {p.relative_to(output).as_posix(): file_sha256(p)
                                     for p in sorted(output.rglob("*")) if p.is_file() and p.name != "summary.json"}
    except Exception as exc:
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        write_json(output / "summary.json", report)
        raise
    write_json(output / "summary.json", report)
    return output


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/bm25.json")
    parser.add_argument("--datasets", nargs="+", choices=["train_gold", "test_queries"], default=["train_gold", "test_queries"])
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, default=32, help="Query rows only; catalog always stays complete")
    size.add_argument("--full", action="store_true")
    size.add_argument("--query-ids", help="JSON list of train query IDs, retaining source order")
    parser.add_argument("--run-id")
    parser.add_argument("--processed-dir", help="Override the canonical processed directory with hash-pinned derived inputs")
    parser.add_argument("--processed-manifest-sha256", help="Required pinned manifest hash for derived inputs")
    args = parser.parse_args()
    path = Path(args.config)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    query_ids = None
    if args.query_ids:
        ids_path = Path(args.query_ids)
        if not ids_path.is_absolute():
            ids_path = PROJECT_ROOT / ids_path
        query_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    output = run_bm25(BM25Config.load(path), args.datasets,
                      None if args.full or query_ids is not None else args.limit, args.run_id, query_ids,
                      processed_dir=args.processed_dir, processed_manifest_sha256=args.processed_manifest_sha256)
    print("Artifacts:", output, flush=True)


if __name__ == "__main__":
    main()
