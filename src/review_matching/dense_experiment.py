"""Reproducible configured-method exact retrieval on existing frozen embeddings."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import shutil
import time
import uuid

import numpy as np
import torch

from .dense import (METHODS, exact_gold_ranks, paired_comparison, rank_batch,
                    rank_metrics, score_batch, validate_vectors)
from .encoder_data import file_sha256, load_source
from .paths import PROJECT_ROOT, load_project_config, project_path


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_config(path):
    config = read_json(path)
    required = {"encoder_run", "encoder_artifact_manifest", "bm25_run", "screen_query_ids",
                "methods", "top_k", "batch_size", "cpu_threads", "bootstrap_samples",
                "unit_norm_atol", "mean_consistency_atol", "progress_every"}
    if set(config) != required:
        raise ValueError("Unexpected dense configuration keys")
    for key in ("top_k", "batch_size", "cpu_threads", "bootstrap_samples", "progress_every"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError("Expected positive integer: " + key)
    for key in ("unit_norm_atol", "mean_consistency_atol"):
        if not isinstance(config[key], (int, float)) or not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError("Expected positive finite validation tolerance")
    methods = config["methods"]
    if not isinstance(methods, list) or not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS + ("top3",)):
        raise ValueError("Invalid dense methods")
    return config


def check_hashes(folder, expected):
    for name, digest in expected.items():
        if file_sha256(folder / name) != digest:
            raise ValueError("Artifact hash mismatch: " + name)


def load_inputs(config):
    manifest = read_json(PROJECT_ROOT / "data/source_manifest.json")
    for entry in manifest["files"]:
        path = PROJECT_ROOT / entry["path"]
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise ValueError("Supplied original differs from manifest: " + entry["path"])
    encoder = resolve(config["encoder_run"])
    metadata = read_json(encoder / "summary.json")
    imported = read_json(resolve(config["encoder_artifact_manifest"]))
    if imported["status"] != "verified" or imported["run_id"] != metadata["run_id"]:
        raise ValueError("Invalid encoder import provenance")
    check_hashes(encoder, imported["artifact_sha256"])
    if (metadata["status"] != "complete" or metadata["config"]["query_mode"] != "per_review"
            or not metadata["config"]["normalize"]):
        raise ValueError("Need complete normalized per-review embeddings")
    catalog, catalog_digest = load_source("catalog")
    train, train_digest = load_source("train_gold")
    catalog_ids = [r["item_id"] for r in catalog]
    query_ids = [r["query_id"] for r in train]
    for dataset, ids, digest in (("catalog", catalog_ids, catalog_digest), ("train_gold", query_ids, train_digest)):
        if read_json(encoder / dataset / "ids.json") != ids:
            raise ValueError("Embedding/source ID order mismatch")
        if metadata["datasets"][dataset]["source_sha256"] != digest:
            raise ValueError("Embedding/source hash mismatch: re-encode canonical processed data; raw vectors are historical only")
    positions = {item: i for i, item in enumerate(catalog_ids)}
    gold = np.array([positions[r["item_id"]] for r in train], dtype=np.int32)
    del catalog, train
    products = np.load(encoder / "catalog/products.npy", mmap_mode="r", allow_pickle=False)
    queries = np.load(encoder / "train_gold/queries.npy", mmap_mode="r", allow_pickle=False)
    reviews = np.load(encoder / "train_gold/reviews.npy", mmap_mode="r", allow_pickle=False)
    n, c, d = len(query_ids), len(catalog_ids), products.shape[-1]
    validate_vectors(products, (c, d), config["unit_norm_atol"])
    validate_vectors(queries, (n, d), config["unit_norm_atol"])
    validate_vectors(reviews, (n, 5, d), config["unit_norm_atol"])
    max_mean_error = 0.
    for start in range(0, n, 1024):
        avg = reviews[start:start + 1024].mean(axis=1)
        norms = np.linalg.norm(avg, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("Zero review mean")
        error = float(np.abs(avg / norms - queries[start:start + 1024]).max())
        max_mean_error = max(error, max_mean_error)
    if max_mean_error > config["mean_consistency_atol"]:
        raise ValueError("Cached queries differ from normalized review mean")
    screen_ids = read_json(resolve(config["screen_query_ids"]))
    seed = load_project_config()["seed"]
    expected = sorted(random.Random(seed).sample(range(n), len(screen_ids)))
    if screen_ids != [query_ids[i] for i in expected]:
        raise ValueError("Screen IDs differ from existing seed-42 selection")
    bm25 = resolve(config["bm25_run"])
    bm25_summary = read_json(bm25 / "summary.json")
    if bm25_summary["status"] != "complete":
        raise ValueError("BM25 reference is incomplete")
    check_hashes(bm25, bm25_summary["artifact_sha256"])
    if (read_json(bm25 / "catalog_ids.json") != catalog_ids
            or read_json(bm25 / "train_gold/query_ids.json") != query_ids
            or bm25_summary["catalog_source_sha256"] != catalog_digest
            or bm25_summary["datasets"]["train_gold"]["source_sha256"] != train_digest):
        raise ValueError("BM25 reference/source mismatch")
    bm25_top = np.load(bm25 / "train_gold/top_indices.npy", allow_pickle=False)
    matches = bm25_top == gold[:, None]
    bm25_ranks = np.where(matches.any(axis=1), matches.argmax(axis=1) + 1, bm25_top.shape[1] + 1)
    if not np.isclose((bm25_ranks <= 10).mean(), bm25_summary["datasets"]["train_gold"]["metrics"]["recall@10"]):
        raise ValueError("BM25 metrics failed recomputation")
    provenance = {"originals_verified": len(manifest["files"]),
                  "encoder_artifacts_verified": len(imported["artifact_sha256"]),
                  "encoder_summary_sha256": file_sha256(encoder / "summary.json"),
                  "encoder_artifact_manifest_sha256": file_sha256(resolve(config["encoder_artifact_manifest"])),
                  "encoder_source_manifest_sha256": metadata["source_manifest_sha256"],
                  "current_source_manifest_sha256": file_sha256(PROJECT_ROOT / "data/source_manifest.json"),
                  "source_validation": "individual original hashes and source/ID order verified; AWS manifest retained",
                  "bm25_summary_sha256": file_sha256(bm25 / "summary.json"),
                  "screen_query_ids_sha256": file_sha256(resolve(config["screen_query_ids"])),
                  "resolved_model_revision": metadata["resolved_model_revision"],
                  "model_id": metadata["config"]["model_id"],
                  "max_review_mean_error": max_mean_error,
                  "catalog_shape": list(products.shape), "review_shape": list(reviews.shape)}
    return products, reviews, queries, catalog_ids, query_ids, gold, np.asarray(expected), bm25_ranks, bm25_top, provenance


def evaluate(ranks, individual_ranks, selected_reviews, bm25_ranks, rows, config, seed):
    result = {"queries": len(rows), "methods": {},
              "bm25": rank_metrics(bm25_ranks[rows], max_cutoff=100),
              "any_review_oracle": {"diagnostic_only": True,
                  **rank_metrics(individual_ranks[rows].min(axis=1))},
              "individual_review_recall@10": ((individual_ranks[rows] <= 10).mean(axis=0)).tolist(),
              "medoid_review_position_counts": np.bincount(selected_reviews[rows], minlength=5).tolist()}
    for name in config["methods"]:
        method = {"metrics": rank_metrics(ranks[name][rows]),
                  "vs_bm25": paired_comparison(ranks[name][rows], bm25_ranks[rows], seed, config["bootstrap_samples"])}
        if "mean" in ranks:
            method["vs_mean"] = paired_comparison(ranks[name][rows], ranks["mean"][rows], seed, config["bootstrap_samples"])
        result["methods"][name] = method
    return result


def verify_predictions(predictions, scores, ranks, gold, catalog_size):
    for start in range(0, len(gold), 128):
        idx, val = predictions[start:start + 128], scores[start:start + 128]
        truth = gold[start:start + 128]
        expected = ranks[start:start + 128]
        if (not np.isfinite(val).all() or (np.diff(val, axis=1) > 0).any()
                or (idx < 0).any() or (idx >= catalog_size).any()
                or (np.diff(np.sort(idx, axis=1), axis=1) == 0).any()):
            raise ValueError("Invalid saved candidates/scores")
        tied = np.diff(val, axis=1) == 0
        if (tied & (np.diff(idx, axis=1) < 0)).any():
            raise ValueError("Invalid score tie order")
        found = idx == truth[:, None]
        saved_rank = np.where(found.any(axis=1), found.argmax(axis=1) + 1, idx.shape[1] + 1)
        if not np.array_equal(saved_rank, np.minimum(expected, idx.shape[1] + 1)):
            raise ValueError("Exact ranks and saved candidates disagree")
        if ((expected < 1) | (expected > catalog_size)).any():
            raise ValueError("Gold ranks outside catalog")


def write_tables(output, report):
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["population", "method", "queries", "recall@1", "recall@10", "recall@100",
                         "recall@500", "recall@1000", "mrr@10"])
        for label, evaluation in report["evaluations"].items():
            methods = {k: v["metrics"] for k, v in evaluation["methods"].items()}
            methods.update(bm25=evaluation["bm25"], any_review_oracle=evaluation["any_review_oracle"])
            for name, metrics in methods.items():
                writer.writerow([label, name] + [metrics.get(k, "") for k in
                    ("queries", "recall@1", "recall@10", "recall@100", "recall@500", "recall@1000", "mrr@10")])
    lines = ["# Frozen E5: configured exact retrieval methods", "",
             f"Run: `{report['run_id']}`. Status: {report['status']}.", "",
             "CPU float32 exact search over all catalog products. No ANN, model update or test submission.",
             "Labels are used for development evaluation; screening queries are part of the full set, not a holdout.", "",
             "Mean = normalized mean query; max/top2/top3 = per-product review score aggregation;",
             "medoid = review with highest mean cosine to the other four reviews (query-only selection).", "",
             "Exact score ties use original catalog order; medoid ties use original review order.", "",
             "Any-review oracle chooses the best review using the gold rank: diagnostic only, not deployable.", "",
             "## Development results", "",
             "| Population | Method | N | R@10 | R@100 | R@500 | R@1000 | MRR@10 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for label, evaluation in report["evaluations"].items():
        methods = {k: v["metrics"] for k, v in evaluation["methods"].items()}
        methods.update(bm25=evaluation["bm25"], any_review_oracle=evaluation["any_review_oracle"])
        for name, metrics in methods.items():
            values = [f"{metrics[k]:.3%}" if k in metrics else "—" for k in
                      ("recall@10", "recall@100", "recall@500", "recall@1000")]
            lines.append(f"| {label} | {name} | {metrics['queries']} | " + " | ".join(values) + f" | {metrics['mrr@10']:.6f} |")
    lines += ["", "## Paired Recall@10 changes on the last population", "",
              "| Method | Reference | New hits | New misses | Delta (pp) | Paired bootstrap 95% interval (pp) |",
              "|---|---|---:|---:|---:|---:|"]
    final = list(report["evaluations"].values())[-1]
    for name, method in final["methods"].items():
        for reference in ("mean", "bm25"):
            comparison = method.get("vs_" + reference)
            if comparison is None:
                continue
            lo, hi = comparison["paired_bootstrap_95_interval"]
            lines.append(f"| {name} | {reference} | {comparison['new_hits']} | {comparison['new_misses']} | "
                         f"{comparison['delta_recall@10'] * 100:+.3f} | [{lo * 100:+.3f}, {hi * 100:+.3f}] |")
    lines += ["", "The bootstrap describes paired development-query variability; it does not correct method-selection bias.",
              "Search timings are shared across methods (one matrix multiplication); they are not independent latency benchmarks.",
              "The top-1000 arrays, full gold ranks, individual-review ranks, provenance and code snapshot are in this run folder.",
              "Input/encoder changes, hybrid retrieval and learned ranking remain separate experiments.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_dense(config_path, limit=32, run_id=None):
    config_path = resolve(config_path)
    config = load_config(config_path)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be positive or None")
    seed = load_project_config()["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    run_id = run_id or "dense_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("Invalid run ID")
    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)
    source_names = ["src/review_matching/" + x for x in
                    ("dense.py", "dense_experiment.py", "bm25.py", "encoder_data.py", "paths.py")]
    source_names += ["scripts/dense.py"]
    if "top3" in config["methods"]:
        # Reuse the previously validated top-m arithmetic, keeping the original
        # four-method scorer and its default numerical behavior unchanged.
        from .dense_topm import topm_scores
        source_names.append("src/review_matching/dense_topm.py")
    for name in source_names:
        target = output / "code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / name, target)
    runtime = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
               "platform": platform.platform(), "device": "cpu", "dtype": "float32",
               "cpu_threads": torch.get_num_threads(), "deterministic_algorithms": True,
               "code_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in source_names}}
    write_json(output / "config.json", config)
    write_json(output / "runtime.json", runtime)
    report = {"status": "running", "run_id": run_id, "seed": seed, "search": "exact; no ANN",
              "evaluation": "development evaluation; no held-out split or model fitting",
              "config": config, "evaluations": {}, "completed_queries": 0}
    write_json(output / "summary.json", report)
    tick = time.perf_counter()
    try:
        products, reviews, queries, catalog_ids, query_ids, gold, screen, bm25_ranks, bm25_top, provenance = load_inputs(config)
        report["input_validation"] = provenance
        report["input_validation_seconds"] = time.perf_counter() - tick
        n = len(query_ids) if limit is None else min(limit, len(query_ids))
        query_ids, gold = query_ids[:n], gold[:n]
        if config["top_k"] > len(catalog_ids):
            raise ValueError("top_k exceeds catalog size")
        write_json(output / "catalog_ids.json", catalog_ids)
        write_json(output / "query_ids.json", query_ids)
        np.save(output / "gold_indices.npy", gold, allow_pickle=False)
        storage, ranks = {}, {}
        for name in config["methods"]:
            folder = output / name
            folder.mkdir()
            storage[name] = tuple(np.lib.format.open_memmap(folder / (file + ".npy"), mode="w+", dtype=dtype,
                                                           shape=(n, config["top_k"]))
                                  for file, dtype in (("top_indices", np.int32), ("top_scores", np.float32)))
            ranks[name] = np.zeros(n, dtype=np.int32)
        individual_ranks = np.zeros((n, 5), dtype=np.int32)
        selected = np.zeros(n, dtype=np.int32)
        if limit is None:
            remaining = np.setdiff1d(np.arange(n), screen)
            groups = [("screen", screen), ("remaining", remaining)]
            write_json(output / "screen_query_ids.json", [query_ids[i] for i in screen])
        else:
            groups = [("smoke", np.arange(n))]
        product_tensor = torch.from_numpy(np.array(products, copy=True))
        search_started = time.perf_counter()
        next_progress = config["progress_every"]
        print(json.dumps({"stage": "inputs_verified", **provenance, "selected_queries": n}), flush=True)
        with torch.inference_mode():
            for phase, rows in groups:
                for start in range(0, len(rows), config["batch_size"]):
                    subset = rows[start:start + config["batch_size"]]
                    scores, individual, medoid = score_batch(product_tensor,
                        torch.from_numpy(np.array(reviews[subset], copy=True)),
                        torch.from_numpy(np.array(queries[subset], copy=True)))
                    if "top3" in config["methods"]:
                        scores.update(topm_scores(individual, [3]))
                    for name in config["methods"]:
                        idx, values, batch_ranks = rank_batch(scores[name].numpy(), gold[subset], config["top_k"])
                        storage[name][0][subset], storage[name][1][subset] = idx, values
                        ranks[name][subset] = batch_ranks
                    individual_ranks[subset] = exact_gold_ranks(individual.numpy(), gold[subset])
                    selected[subset] = medoid.numpy()
                    report["completed_queries"] += len(subset)
                    if report["completed_queries"] >= next_progress:
                        print(json.dumps({"stage": phase, "completed": report["completed_queries"], "total": n,
                                          "search_seconds": round(time.perf_counter() - search_started, 2)}), flush=True)
                        write_json(output / "summary.json", report)
                        next_progress += config["progress_every"]
                if phase != "remaining":
                    report["evaluations"][phase] = evaluate(ranks, individual_ranks, selected, bm25_ranks,
                                                            rows, config, seed)
                    write_json(output / "summary.json", report)
                    print(json.dumps({"stage": phase + "_metrics", **report["evaluations"][phase]}), flush=True)
        report["shared_search_seconds"] = time.perf_counter() - search_started
        if limit is None:
            report["evaluations"]["full"] = evaluate(ranks, individual_ranks, selected, bm25_ranks,
                                                     np.arange(n), config, seed)
        np.save(output / "individual_review_gold_ranks.npy", individual_ranks, allow_pickle=False)
        np.save(output / "medoid_review_indices.npy", selected, allow_pickle=False)
        with (output / "per_query.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["query_id", "item_id", "medoid_review_index", "any_review_rank"]
                            + [name + "_rank" for name in config["methods"]])
            for i, query_id in enumerate(query_ids):
                writer.writerow([query_id, catalog_ids[gold[i]], int(selected[i]), int(individual_ranks[i].min())]
                                + [int(ranks[name][i]) for name in config["methods"]])
        for name in config["methods"]:
            predictions, values = storage[name]
            predictions.flush()
            values.flush()
            verify_predictions(predictions, values, ranks[name], gold, len(catalog_ids))
            np.save(output / name / "gold_ranks.npy", ranks[name], allow_pickle=False)
            report.setdefault("top10_mean_overlap", {})[name] = float(np.mean([
                len(set(a[:10]) & set(b[:10])) / 10 for a, b in zip(predictions, storage.get("mean", storage[name])[0])]))
            report.setdefault("top10_bm25_overlap", {})[name] = float(np.mean([
                len(set(a[:10]) & set(b[:10])) / 10 for a, b in zip(predictions, bm25_top[:n])]))
        report["saved_prediction_validation"] = "all rows: finite sorted unique candidates, catalog range, tie order, exact rank consistency"
        report["status"] = "complete"
        report["seconds"] = time.perf_counter() - tick
        write_tables(output, report)
        report["artifact_sha256"] = {p.relative_to(output).as_posix(): file_sha256(p)
                                     for p in sorted(output.rglob("*")) if p.is_file() and p.name != "summary.json"}
    except BaseException as exc:
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        write_json(output / "summary.json", report)
        raise
    write_json(output / "summary.json", report)
    print(json.dumps({"stage": "complete", "run_id": run_id, "seconds": report["seconds"],
                      "evaluations": report["evaluations"]}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dense_four_methods.json")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, default=32)
    size.add_argument("--full", action="store_true")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    output = run_dense(args.config, None if args.full else args.limit, args.run_id)
    print("Artifacts:", output, flush=True)


if __name__ == "__main__":
    main()
