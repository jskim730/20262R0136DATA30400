"""Reproducible encoder-only runs shared by notebook and command line."""

from dataclasses import replace
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

from .encoder_data import file_sha256, load_source, product_text, query_texts
from .encoding import EncoderConfig, TextEncoder, mean_reviews
from .paths import PROJECT_ROOT, load_project_config, project_path
from .data_contract import data_configuration


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def encode_rows(encoder, rows, dataset):
    settings = encoder.settings
    if dataset == "catalog":
        texts = [product_text(row, settings.product_fields) for row in rows]
        vectors, stats = encoder.encode(texts, "passage")
        return {"products": vectors}, [row["item_id"] for row in rows], stats
    texts = query_texts(rows, settings.query_mode, settings.review_separator)
    vectors, stats = encoder.encode(texts, "query")
    if settings.query_mode == "per_review":
        # Flattening and restoring use the same query-major review order.
        vectors = vectors.reshape(len(rows), 5, -1)
        averaged = mean_reviews(torch.from_numpy(vectors), settings.normalize).numpy()
        arrays = {"reviews": vectors, "queries": averaged}
    else:
        arrays = {"queries": vectors}
    return arrays, [row["query_id"] for row in rows], stats


def runtime_info():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, timeout=10)
        commit = commit.stdout.strip() if commit.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        commit = None
    packages = sorted((d.metadata.get("Name", "unknown"), d.version)
                      for d in importlib.metadata.distributions())
    # A Git commit alone misses local edits and is absent in code-only ZIPs.
    code_files = sorted((PROJECT_ROOT / "src/review_matching").glob("*.py"))
    code_files.append(PROJECT_ROOT / "scripts/encode.py")
    code_hashes = {p.relative_to(PROJECT_ROOT).as_posix(): file_sha256(p) for p in code_files}
    return {"python": sys.version, "packages": dict(packages), "git_commit": commit,
            "code_sha256": code_hashes,
            "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available()}


def run_encoding(config, datasets=("catalog", "train_gold", "test_queries"), limit=32,
                 run_id=None):
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("Choose one or more unique datasets")
    if set(datasets) - {"catalog", "train_gold", "test_queries"}:
        raise ValueError("Unsupported dataset")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive, or None for a full run")
    if run_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"encoder_{stamp}_{uuid.uuid4().hex[:8]}"
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("run_id must contain only letters, digits, underscores and hyphens")
    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)
    seed = load_project_config()["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # No changes to the host's deterministic-algorithm or cuDNN settings.
    report = {"status": "running", "run_id": run_id, "seed": seed,
              "scope": "encoder inference only; no retrieval, training, or submission",
              "limit_per_dataset": limit, "config": config.to_dict(), "datasets": {},
              "source_manifest_sha256": file_sha256(PROJECT_ROOT / "data/source_manifest.json"),
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    report["input_data"] = data_configuration()
    write_json(output / "config.json", config.to_dict())
    write_json(output / "runtime.json", runtime_info())
    write_json(output / "summary.json", report)
    started = time.perf_counter()
    try:
        # Validate original bytes before any model download or embedding work.
        inputs = {}
        for dataset in datasets:
            rows, digest = load_source(dataset)
            inputs[dataset] = rows if limit is None else rows[:limit]
            report["datasets"][dataset] = {"source_sha256": digest, "total_source_rows": len(rows),
                                            "encoded_rows": len(inputs[dataset])}
        encoder = TextEncoder.load(config, PROJECT_ROOT / "cache/huggingface")
        report["resolved_model_revision"] = encoder.resolved_revision
        if config.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(config.device)
        for dataset, rows in inputs.items():
            tick = time.perf_counter()
            arrays, ids, stats = encode_rows(encoder, rows, dataset)
            folder = output / dataset
            folder.mkdir()
            write_json(folder / "ids.json", ids)
            shapes = {}
            for name, array in arrays.items():
                if array.dtype != np.float32 or not np.isfinite(array).all():
                    raise ValueError("Invalid embedding dtype or non-finite values")
                np.save(folder / (name + ".npy"), array, allow_pickle=False)
                shapes[name] = list(array.shape)
            report["datasets"][dataset].update({"shapes": shapes, "dtype": "float32",
                                                "token_stats": stats,
                                                "seconds": time.perf_counter() - tick})
            write_json(output / "summary.json", report)
            print(json.dumps({"dataset": dataset, "rows": len(ids), "shapes": shapes,
                              "truncated_fraction": stats["truncated_fraction"]}))
        report["status"] = "complete"
        report["seconds"] = time.perf_counter() - started
        report["cuda_peak_allocated_bytes"] = (torch.cuda.max_memory_allocated(config.device)
                                                  if config.device.startswith("cuda") else None)
    except Exception as exc:
        # Preserve partial outputs and an error class, never source text.
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        write_json(output / "summary.json", report)
        raise
    write_json(output / "summary.json", report)
    if report["status"] == "complete":
        write_json(output / "encoder_artifacts.json", {
            "status":"verified", "run_id":run_id, "full":limit is None,
            "input_data":report["input_data"],
            "artifact_sha256":{p.relative_to(output).as_posix():file_sha256(p)
                               for p in output.rglob("*") if p.is_file() and p.name != "encoder_artifacts.json"}})
    return output


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--datasets", nargs="+", choices=["catalog", "train_gold", "test_queries"],
                        default=["catalog", "train_gold", "test_queries"])
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, default=32)
    size.add_argument("--full", action="store_true")
    parser.add_argument("--query-mode", choices=["per_review", "concat"])
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, help="Fixed-batch path only; GPU config uses batch_candidates")
    parser.add_argument("--run-id")
    parser.add_argument("--gpu-config", help="Optional measured GPU batching/precision config")
    args = parser.parse_args()
    if args.gpu_config and args.batch_size is not None:
        parser.error("Use batch_candidates in --gpu-config instead of --batch-size")
    path = Path(args.config)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    config = EncoderConfig.load(path)
    changes = {key: getattr(args, key) for key in ("query_mode", "device", "batch_size")
               if getattr(args, key) is not None}
    config = replace(config, **changes)
    if args.gpu_config:
        from .encoder_gpu import GPUEncodingConfig, run_gpu_encoding
        gpu_path = Path(args.gpu_config)
        if not gpu_path.is_absolute():
            gpu_path = PROJECT_ROOT / gpu_path
        output = run_gpu_encoding(config, GPUEncodingConfig.load(gpu_path), args.datasets,
                                  None if args.full else args.limit, args.run_id)
    else:
        output = run_encoding(config, args.datasets, None if args.full else args.limit, args.run_id)
    print("Artifacts:", output)


if __name__ == "__main__":
    main()
