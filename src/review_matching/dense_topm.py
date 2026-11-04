"""Bounded top-3/top-4 development comparison, preserving the selected top-2 run."""

import argparse
import csv
from datetime import datetime, timezone
import json
import platform
import shutil
import time
import uuid

import numpy as np
import torch

from .dense import exact_gold_ranks, paired_comparison, rank_batch, rank_metrics, score_batch
from .dense_experiment import (check_hashes, load_config, load_inputs, read_json, resolve,
                               verify_predictions, write_json)
from .encoder_data import file_sha256
from .paths import PROJECT_ROOT, load_project_config, project_path


def topm_scores(individual_scores, counts):
    """[B,5,C] -> top-m means [B,C]; select reviews separately for each product."""
    if individual_scores.ndim != 3 or individual_scores.shape[1] != 5:
        raise ValueError("Expected [B,5,C] individual scores")
    if not counts or any(type(m) is not int or not 1 <= m <= 5 for m in counts):
        raise ValueError("Expected review counts between 1 and 5")
    ordered = individual_scores.sort(dim=1, descending=True).values
    return {f"top{m}": ordered[:, :m].mean(dim=1) for m in counts}


def metrics_for_rows(ranks, references, rows, seed, bootstrap_samples):
    return {name: {"metrics": rank_metrics(values[rows]),
                   "vs_top2": paired_comparison(values[rows], references["top2"][rows], seed, bootstrap_samples)}
            for name, values in ranks.items()}


def run_topm(config_path, run_id=None):
    config = read_json(resolve(config_path))
    if set(config) != {"reference_config", "reference_run", "reference_summary_sha256", "review_counts"}:
        raise ValueError("Invalid top-m refinement configuration")
    counts = config["review_counts"]
    if not isinstance(counts, list) or not counts or len(set(counts)) != len(counts) or any(type(m) is not int or m not in (3, 4) for m in counts):
        raise ValueError("This bounded refinement evaluates top-3 and/or top-4")
    base = load_config(resolve(config["reference_config"]))
    reference = resolve(config["reference_run"])
    if file_sha256(reference / "summary.json") != config["reference_summary_sha256"]:
        raise ValueError("Development reference changed")
    original = read_json(reference / "summary.json")
    if original["status"] != "complete" or original["config"] != base:
        raise ValueError("Reference configuration mismatch")
    check_hashes(reference, original["artifact_sha256"])
    seed = load_project_config()["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(base["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    run_id = run_id or "dense_topm_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("Invalid run ID")
    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)
    names = ["src/review_matching/" + x for x in ("dense_topm.py", "dense.py", "dense_experiment.py",
             "bm25.py", "encoder_data.py", "paths.py")] + ["scripts/check_dense_topm.py"]
    for name in names:
        destination = output / "code" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / name, destination)
    write_json(output / "config.json", {**config, "retrieval_config": base})
    write_json(output / "runtime.json", {"python": platform.python_version(), "numpy": np.__version__,
        "torch": torch.__version__, "device": "cpu", "dtype": "float32", "cpu_threads": torch.get_num_threads(),
        "deterministic_algorithms": True, "code_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in names}})
    report = {"status": "running", "run_id": run_id, "seed": seed, "config": config, "evaluations": {},
              "scope": "frozen E5 exact search; top-3/top-4 refinement; no encoding or training",
              "evaluation": "same development queries; screening is part of full set; not held out"}
    tick = time.perf_counter()
    write_json(output / "summary.json", report)
    try:
        products, reviews, queries, catalog_ids, query_ids, gold, screen, _, _, provenance = load_inputs(base)
        n = len(query_ids)
        references = {name: np.load(reference / name / "gold_ranks.npy", allow_pickle=False) for name in ("mean", "max", "top2")}
        if (read_json(reference / "query_ids.json") != query_ids or read_json(reference / "catalog_ids.json") != catalog_ids
                or not np.array_equal(np.load(reference / "gold_indices.npy", allow_pickle=False), gold)):
            raise ValueError("Reference query/catalog/gold alignment mismatch")
        write_json(output / "query_ids.json", query_ids)
        write_json(output / "catalog_ids.json", catalog_ids)
        write_json(output / "screen_query_ids.json", [query_ids[i] for i in screen])
        ranks = {f"top{m}": np.zeros(n, dtype=np.int32) for m in counts}
        storage = {}
        for name in ranks:
            folder = output / name
            folder.mkdir()
            storage[name] = tuple(np.lib.format.open_memmap(folder / (key + ".npy"), mode="w+", dtype=dtype,
                shape=(n, base["top_k"])) for key, dtype in (("top_indices", np.int32), ("top_scores", np.float32)))
        completed, next_progress = 0, base["progress_every"]
        product_tensor = torch.from_numpy(np.array(products, copy=True))
        search_tick = time.perf_counter()
        with torch.inference_mode():
            for phase, rows in (("screen", screen), ("remaining", np.setdiff1d(np.arange(n), screen))):
                for start in range(0, len(rows), base["batch_size"]):
                    subset = rows[start:start + base["batch_size"]]
                    combined, individual, _ = score_batch(product_tensor,
                        torch.from_numpy(np.array(reviews[subset], copy=True)), torch.from_numpy(np.array(queries[subset], copy=True)))
                    if not np.array_equal(exact_gold_ranks(combined["top2"].numpy(), gold[subset]), references["top2"][subset]):
                        raise ValueError("Top-2 reference ranks changed during refinement")
                    for name, values in topm_scores(individual, counts).items():
                        idx, scores, batch_ranks = rank_batch(values.numpy(), gold[subset], base["top_k"])
                        storage[name][0][subset], storage[name][1][subset] = idx, scores
                        ranks[name][subset] = batch_ranks
                    completed += len(subset)
                    if completed >= next_progress:
                        print(json.dumps({"stage": phase, "completed": completed, "total": n,
                            "seconds": round(time.perf_counter() - search_tick, 2)}), flush=True)
                        next_progress += base["progress_every"]
                if phase == "screen":
                    report["evaluations"]["screen"] = metrics_for_rows(ranks, references, screen, seed, base["bootstrap_samples"])
                    print(json.dumps({"stage": "screen_metrics", "conditions": report["evaluations"]["screen"]}), flush=True)
                    write_json(output / "summary.json", report)
        report["evaluations"]["full"] = metrics_for_rows(ranks, references, np.arange(n), seed, base["bootstrap_samples"])
        report["references"] = {name: rank_metrics(values) for name, values in references.items()}
        for name, values in ranks.items():
            storage[name][0].flush()
            storage[name][1].flush()
            verify_predictions(*storage[name], values, gold, len(catalog_ids))
            np.save(output / name / "gold_ranks.npy", values, allow_pickle=False)
        with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["population", "method", "queries", "recall@10", "recall@100", "recall@1000", "mrr@10"])
            for population, methods in report["evaluations"].items():
                for name, condition in methods.items():
                    metric = condition["metrics"]
                    writer.writerow([population, name] + [metric[k] for k in ("queries", "recall@10", "recall@100", "recall@1000", "mrr@10")])
        report.update(status="complete", seconds=time.perf_counter() - tick, input_validation=provenance,
                      reference_top2_ranks_identical_for_all_queries=True, prediction_validation="all saved rows validated")
        report["artifact_sha256"] = {p.relative_to(output).as_posix(): file_sha256(p) for p in sorted(output.rglob("*"))
                                     if p.is_file() and p.name != "summary.json"}
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        write_json(output / "summary.json", report)
        raise
    write_json(output / "summary.json", report)
    print(json.dumps({"stage": "complete", "run_id": run_id, "evaluations": report["evaluations"]}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dense_topm_refinement.json")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    print("Artifacts:", run_topm(args.config, args.run_id), flush=True)


if __name__ == "__main__":
    main()
