"""Label-free test retrieval with the exact scorer verified on train_gold."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import platform
import random
import shutil
import time
import uuid
import json

import numpy as np
import torch

from .bm25 import deterministic_top_k
from .bm25_experiment import validate_submission
from .dense import METHODS, score_batch, validate_vectors
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .dense_topm import topm_scores
from .encoder_data import file_sha256, load_source
from .paths import PROJECT_ROOT, load_project_config, project_path


def load_submission_config(path):
    config = read_json(path)
    expected = {"encoder_run", "encoder_artifact_manifest", "selection_run", "selection_summary_sha256",
                "method", "batch_size", "cpu_threads", "unit_norm_atol", "mean_consistency_atol", "progress_every"}
    if set(config) != expected or config["method"] not in METHODS + ("top3", "top4"):
        raise ValueError("Invalid dense submission configuration")
    for key in ("batch_size", "cpu_threads", "progress_every"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError("Expected positive integer: " + key)
    for key in ("unit_norm_atol", "mean_consistency_atol"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError("Expected positive validation tolerance")
    return config


def retrieve_top10(products, reviews, queries, config, stage):
    """[C,D], [N,5,D], [N,D] -> [N,10] indices/scores, without gold labels."""
    indices = np.empty((len(reviews), 10), dtype=np.int32)
    values = np.empty((len(reviews), 10), dtype=np.float32)
    product_tensor = torch.from_numpy(np.array(products, copy=True))
    tick = time.perf_counter()
    next_progress = config["progress_every"]
    with torch.inference_mode():
        for start in range(0, len(reviews), config["batch_size"]):
            stop = min(start + config["batch_size"], len(reviews))
            combined, individual, _ = score_batch(product_tensor,
                torch.from_numpy(np.array(reviews[start:stop], copy=True)),
                torch.from_numpy(np.array(queries[start:stop], copy=True)))
            if config["method"] in ("top3", "top4"):
                combined.update(topm_scores(individual, [int(config["method"][-1])]))
            scores = combined[config["method"]].numpy()
            for row, score in enumerate(scores, start):
                indices[row] = deterministic_top_k(score, 10)
                values[row] = score[indices[row]]
            if stop >= next_progress:
                print(json.dumps({"stage": stage, "completed": stop, "total": len(reviews),
                                  "seconds": round(time.perf_counter() - tick, 2)}), flush=True)
                next_progress += config["progress_every"]
    if (not np.isfinite(values).all() or (np.diff(values, axis=1) > 0).any()
            or (indices < 0).any() or (indices >= len(products)).any()
            or (np.diff(np.sort(indices, axis=1), axis=1) == 0).any()):
        raise ValueError("Invalid retrieved top-10 candidates")
    if ((np.diff(values, axis=1) == 0) & (np.diff(indices, axis=1) < 0)).any():
        raise ValueError("Invalid score tie order")
    return indices, values


def write_submission(path, query_ids, catalog_ids, indices):
    if indices.shape != (len(query_ids), 10):
        raise ValueError("Expected ten predictions per query")
    if not np.issubdtype(indices.dtype, np.integer) or (indices < 0).any() or (indices >= len(catalog_ids)).any():
        raise ValueError("Predictions must be valid integer catalog positions")
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for query_id, row in zip(query_ids, indices):
            writer.writerow([query_id] + [catalog_ids[int(i)] for i in row])
    return validate_submission(path, query_ids, catalog_ids)


def selected_condition(selection, selected, method):
    """Normalize the four-method and top-m run metadata to one condition."""
    methods = selected["evaluations"]["full"]
    if "methods" in methods:
        methods = methods["methods"]
    if method not in methods:
        raise ValueError("Selected method missing from development evaluation")
    encoder_config = selected.get("config", {})
    if "encoder_run" not in encoder_config:
        encoder_config = read_json(selection / "config.json")["retrieval_config"]
    return encoder_config, methods[method]


def load_submission_inputs(config):
    manifest = read_json(PROJECT_ROOT / "data/source_manifest.json")
    for entry in manifest["files"]:
        path = PROJECT_ROOT / entry["path"]
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise ValueError("Original differs from manifest: " + entry["path"])
    encoder = resolve(config["encoder_run"])
    imported = read_json(resolve(config["encoder_artifact_manifest"]))
    metadata = read_json(encoder / "summary.json")
    if (metadata["status"] != "complete" or imported["status"] != "verified"
            or metadata["run_id"] != imported["run_id"]
            or metadata["config"]["query_mode"] != "per_review" or not metadata["config"]["normalize"]):
        raise ValueError("Need verified normalized per-review encoder artifacts")
    check_hashes(encoder, imported["artifact_sha256"])
    selection = resolve(config["selection_run"])
    if file_sha256(selection / "summary.json") != config["selection_summary_sha256"]:
        raise ValueError("Selected development result changed")
    selected = read_json(selection / "summary.json")
    method = config["method"]
    selected_config, condition = selected_condition(selection, selected, method)
    if (selected["status"] != "complete"
            or resolve(selected_config["encoder_run"]).resolve() != encoder.resolve()):
        raise ValueError("Submission does not match selected encoder/method")
    check_hashes(selection, selected["artifact_sha256"])
    # The submitted scorer and tie handling must match the evaluated implementation.
    runtime = read_json(selection / "runtime.json")
    scoring_names = ["src/review_matching/dense.py", "src/review_matching/bm25.py"]
    if method in ("top3", "top4"):
        scoring_names.append("src/review_matching/dense_topm.py")
    for name in scoring_names:
        if file_sha256(PROJECT_ROOT / name) != runtime["code_sha256"][name]:
            raise ValueError("Scoring implementation changed since development evaluation")
    ids, digests = {}, {}
    for dataset, key in (("catalog", "item_id"), ("test_queries", "query_id")):
        rows, digest = load_source(dataset)
        ids[dataset] = [row[key] for row in rows]
        digests[dataset] = digest
        if (ids[dataset] != read_json(encoder / dataset / "ids.json")
                or digest != metadata["datasets"][dataset]["source_sha256"]
                or len(rows) != metadata["datasets"][dataset]["encoded_rows"]):
            raise ValueError("Embedding source/ID order/full coverage mismatch")
        del rows
    products = np.load(encoder / "catalog/products.npy", mmap_mode="r", allow_pickle=False)
    reviews = np.load(encoder / "test_queries/reviews.npy", mmap_mode="r", allow_pickle=False)
    queries = np.load(encoder / "test_queries/queries.npy", mmap_mode="r", allow_pickle=False)
    n, c, d = len(ids["test_queries"]), len(ids["catalog"]), products.shape[-1]
    validate_vectors(products, (c, d), config["unit_norm_atol"])
    validate_vectors(reviews, (n, 5, d), config["unit_norm_atol"])
    validate_vectors(queries, (n, d), config["unit_norm_atol"])
    max_error = 0.
    for start in range(0, n, 1024):
        avg = reviews[start:start + 1024].mean(axis=1)
        norm = np.linalg.norm(avg, axis=-1, keepdims=True)
        if (norm == 0).any():
            raise ValueError("Zero mean review vector")
        max_error = max(max_error, float(np.abs(avg / norm - queries[start:start + 1024]).max()))
    if max_error > config["mean_consistency_atol"]:
        raise ValueError("Cached mean/review mismatch")
    # Label-free train replay verifies the submission path against saved rankings.
    replay_n = min(config["batch_size"], condition["metrics"]["queries"])
    replay_idx, replay_scores = retrieve_top10(products,
        np.load(encoder / "train_gold/reviews.npy", mmap_mode="r", allow_pickle=False)[:replay_n],
        np.load(encoder / "train_gold/queries.npy", mmap_mode="r", allow_pickle=False)[:replay_n], config, "train_replay")
    expected_idx = np.load(selection / method / "top_indices.npy", mmap_mode="r", allow_pickle=False)[:replay_n, :10]
    expected_scores = np.load(selection / method / "top_scores.npy", mmap_mode="r", allow_pickle=False)[:replay_n, :10]
    if not np.array_equal(replay_idx, expected_idx) or not np.array_equal(replay_scores, expected_scores):
        raise ValueError("Submission path differs from verified development rankings")
    provenance = {"originals_verified": len(manifest["files"]), "encoder_files_verified": len(imported["artifact_sha256"]),
                  "source_sha256": digests, "source_manifest_sha256": file_sha256(PROJECT_ROOT / "data/source_manifest.json"),
                  "encoder_artifact_manifest_sha256": file_sha256(resolve(config["encoder_artifact_manifest"])),
                  "selection_summary_sha256": config["selection_summary_sha256"],
                  "development_metrics": condition["metrics"],
                  "train_replay_exact_match_rows": replay_n, "max_review_mean_error": max_error,
                  "model_id": metadata["config"]["model_id"], "model_revision": metadata["resolved_model_revision"],
                  "products_shape": list(products.shape), "test_reviews_shape": list(reviews.shape)}
    return products, reviews, queries, ids["catalog"], ids["test_queries"], provenance


def run_submission(config_path, limit=32, run_id=None):
    config = load_submission_config(resolve(config_path))
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be positive or None")
    seed = load_project_config()["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    run_id = run_id or "dense_submission_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("Invalid run ID")
    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)
    sources = ["src/review_matching/" + x for x in ("dense.py", "dense_experiment.py", "dense_submission.py",
                "dense_topm.py", "bm25.py", "bm25_experiment.py", "encoder_data.py", "paths.py")] + ["scripts/submit_dense.py"]
    for name in sources:
        target = output / "code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / name, target)
    write_json(output / "config.json", config)
    write_json(output / "runtime.json", {"python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "platform": platform.platform(), "device": "cpu", "dtype": "float32",
        "cpu_threads": torch.get_num_threads(), "deterministic_algorithms": True,
        "code_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in sources}})
    report = {"status": "running", "run_id": run_id, "seed": seed, "method": config["method"],
              "search": "exact; no ANN", "config": config, "kaggle_score": None,
              "scope": "frozen dense inference; no fitting, test labels or upload"}
    write_json(output / "summary.json", report)
    started = time.perf_counter()
    try:
        products, reviews, queries, catalog_ids, query_ids, provenance = load_submission_inputs(config)
        report["input_validation"] = provenance
        total = len(query_ids)
        n = total if limit is None else min(limit, total)
        query_ids = query_ids[:n]
        indices, values = retrieve_top10(products, reviews[:n], queries[:n], config, "test_retrieval")
        write_json(output / "query_ids.json", query_ids)
        write_json(output / "catalog_ids.json", catalog_ids)
        np.save(output / "top_indices.npy", indices, allow_pickle=False)
        np.save(output / "top_scores.npy", values, allow_pickle=False)
        filename = "dense_" + config["method"] + ("_submission.csv" if limit is None else "_preview.csv")
        report["csv_validation"] = write_submission(output / filename, query_ids, catalog_ids, indices)
        report.update(csv=filename, total_test_queries=total, retrieved_queries=n,
                      full_submission=limit is None, seconds=time.perf_counter() - started, status="complete")
        report["artifact_sha256"] = {p.relative_to(output).as_posix(): file_sha256(p)
            for p in sorted(output.rglob("*")) if p.is_file() and p.name != "summary.json"}
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        write_json(output / "summary.json", report)
        raise
    write_json(output / "summary.json", report)
    print(json.dumps({"stage": "complete", "run_id": run_id, "csv": report["csv"],
                      "csv_validation": report["csv_validation"], "seconds": report["seconds"]}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dense_top2_submission.json")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, default=32)
    size.add_argument("--full", action="store_true")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    output = run_submission(args.config, None if args.full else args.limit, args.run_id)
    print("Artifacts:", output, flush=True)


if __name__ == "__main__":
    main()
