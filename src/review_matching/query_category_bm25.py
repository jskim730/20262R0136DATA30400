"""Query-only category expansion diagnostic, with oracle and held-out predictions."""

from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
import time

import numpy as np
import torch

from .bm25 import BM25Config, BM25Index, review_query
from .category_graph.model import category_probabilities
from .dense import paired_comparison, rank_metrics
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256
from .lora_data import load_training_sources
from .lora_model import ConditionalCategoryHead


def count_weight(count, mode):
    if count == 0:
        return 0.
    if mode == "raw":
        return float(count)
    if mode == "binary":
        return 1.
    if mode == "log":
        return 1. + math.log(count)
    raise ValueError("Literal append is defined here for raw/binary/log query weighting only")


def append_path_scores(index, baseline_scores, review_counts, path):
    """Exactly reproduce appending one path, preserving the baseline query weighting."""
    scores = baseline_scores.copy()
    for term, added in Counter(index.tokenize(path)).items():
        posting = index.postings.get(term)
        if posting is not None:
            before = review_counts.get(term, 0)
            delta = count_weight(before + added, index.config.query_weighting) - count_weight(before, index.config.query_weighting)
            positions, weights = posting
            scores[positions] += delta * weights
    return scores


def gold_rank(scores, gold):
    """Exact 1-based full-catalog rank, using baseline catalog-order ties."""
    value = scores[gold]
    return int(1 + np.count_nonzero(scores > value) + np.count_nonzero(scores[:gold] == value))


def recipes(settings):
    result = {"baseline": {"kind": "baseline"}}
    for source in ("oracle", "predicted"):
        gates = settings["predicted_confidence_thresholds"] if source == "predicted" else [0.]
        for depth in settings["depths"]:
            for gate in gates:
                suffix = f"_gate{gate:g}" if gate else ""
                result[f"{source}_append_d{depth}{suffix}"] = {
                    "kind": "append", "source": source, "depth": depth, "threshold": gate}
                for weight in settings["category_score_weights"]:
                    result[f"{source}_weighted_d{depth}_w{weight:g}{suffix}"] = {
                        "kind": "weighted", "source": source, "depth": depth, "weight": weight, "threshold": gate}
    return result


def choose_recipe(ranks, candidates, positions):
    # Selection uses calibration only; baseline wins exact ties to prefer no change.
    return max(candidates, key=lambda name: (np.mean(ranks[name][positions] <= 10),
                 np.where(ranks[name][positions] <= 10, 1 / ranks[name][positions], 0).mean(),
                 name == "baseline", name))


def run_query_category_bm25(config, run_id):
    for key in ("calibration_queries", "evaluation_queries", "prediction_batch", "cpu_threads", "bootstrap_samples", "log_every"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (not config["depths"] or not set(config["depths"]) <= {1, 2, 3, 4}
            or any(not math.isfinite(w) or w <= 0 for w in config["category_score_weights"])
            or any(not 0 <= t <= 1 for t in config["predicted_confidence_thresholds"])):
        raise ValueError("Invalid expansion grid")
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("Use a simple unique run ID")
    output = resolve("runs") / run_id
    if output.exists():
        raise FileExistsError(f"Run exists: {output}")
    torch.set_num_threads(config["cpu_threads"])
    started = time.perf_counter()
    catalog, rows, tree, gold, sources = load_training_sources()
    reference, lora, encoder = (resolve(config[k]) for k in ("bm25_reference", "lora_run", "encoder_run"))
    baseline = read_json(reference / "summary.json")
    if (baseline["status"] != "complete" or baseline["catalog_source_sha256"] != sources["catalog"]
            or baseline["datasets"]["train_gold"]["source_sha256"] != sources["train_gold"]):
        raise ValueError("BM25 reference and canonical source hashes differ")
    bm25_files = ("config.json", "catalog_ids.json", "train_gold/query_ids.json", "train_gold/top_indices.npy")
    check_hashes(reference, {name: baseline["artifact_sha256"][name] for name in bm25_files})
    if (read_json(reference / "catalog_ids.json") != [r["item_id"] for r in catalog]
            or read_json(reference / "train_gold/query_ids.json") != [r["query_id"] for r in rows]):
        raise ValueError("BM25 catalog/query order differs")
    lora_artifacts = read_json(lora / "artifacts.json")["artifact_sha256"]
    check_hashes(lora, {name: lora_artifacts[name] for name in ("config.json", "splits.json", "category_head.pt", "best.pt")})
    enc_manifest = read_json(encoder / "encoder_artifacts.json")
    enc_files = ("summary.json", "train_gold/ids.json", "train_gold/reviews.npy")
    check_hashes(encoder, {name: enc_manifest["artifact_sha256"][name] for name in enc_files})
    metadata = read_json(encoder / "summary.json")
    if (metadata["training_run"] != lora.name or metadata["adapter_best_sha256"] != lora_artifacts["best.pt"]
            or metadata["datasets"]["train_gold"]["source_sha256"] != sources["train_gold"]
            or read_json(encoder / "train_gold/ids.json") != [r["query_id"] for r in rows]):
        raise ValueError("Query embedding/head/source provenance mismatch")
    split = read_json(lora / "splits.json")
    np.testing.assert_array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(len(rows)))
    rng = np.random.default_rng(config["seed"])
    selected = []
    for name, count in (("valid", config["calibration_queries"]), ("test", config["evaluation_queries"])):
        if count > len(split[name]):
            raise ValueError("Requested sample exceeds the existing development partition")
        selected.append(np.sort(rng.choice(split[name], size=count, replace=False)))
    queries = np.concatenate(selected)
    if np.isin(queries, split["train"]).any() or len(np.unique(queries)) != len(queries):
        raise ValueError("Query category evaluation may not contain the head's training rows")
    reviews = np.load(encoder / "train_gold/reviews.npy", mmap_mode="r", allow_pickle=False)
    if reviews.shape[:2] != (len(rows), 5) or reviews.dtype != np.float32:
        raise ValueError("Expected query-major five-review float32 vectors")
    vectors = torch.from_numpy(np.array(reviews[queries]))
    if not torch.isfinite(vectors).all():
        raise ValueError("Non-finite query vectors")
    head_cfg = read_json(lora / "config.json")["category"]
    head = ConditionalCategoryHead(vectors.shape[-1], tree, head_cfg["hidden_dim"],
                                   head_cfg["dropout"], head_cfg["level_weights"])
    head.load_state_dict(torch.load(lora / "category_head.pt", map_location="cpu", weights_only=True), strict=True)
    head.eval()
    probs = category_probabilities(head, tree, vectors, config["prediction_batch"])
    predicted = np.stack([p.argmax(1).numpy() for p in probs], axis=1)
    confidence = np.stack([p.max(1).values.numpy() for p in probs], axis=1)
    labels = tree.labels([rows[int(q)]["category_path"] for q in queries]).numpy()
    del vectors, reviews, probs, head
    settings = BM25Config.load(reference / "config.json")
    if settings.query_weighting not in {"raw", "binary", "log"}:
        raise ValueError("This expansion diagnostic requires raw/binary/log BM25")
    print(f"Verified {len(catalog):,} catalog documents | {len(selected[0])}/{len(selected[1])} calibration/evaluation queries", flush=True)
    index = BM25Index(catalog, settings)
    del catalog
    print("Built unchanged catalog BM25 index; adding category words to queries only", flush=True)
    variants = recipes(config)
    ranks = {name: np.zeros(len(queries), dtype=np.int32) for name in variants}
    cached = np.load(reference / "train_gold/top_indices.npy", mmap_mode="r", allow_pickle=False)
    control = np.zeros(len(queries), dtype=np.int32)
    shuffled = labels[rng.permutation(len(queries))]
    ncal = len(selected[0])
    selected_methods = None

    @lru_cache(maxsize=800)
    def category_score(depth, node):
        text = " > ".join(tree.levels[depth - 1][node])
        return index.score(text)[0]

    for i, query in enumerate(queries):
        if i == ncal:
            positions = np.arange(ncal)
            selected_methods = {}
            for source in ("oracle", "predicted"):
                candidates = ["baseline"] + [name for name, spec in variants.items() if spec.get("source") == source]
                selected_methods[source] = choose_recipe(ranks, candidates, positions)
            print(f"Selected using calibration only: {selected_methods}", flush=True)
        row = rows[int(query)]
        text = review_query(row, settings.review_separator)
        base, _ = index.score(text)
        counts = Counter(index.tokenize(text))
        truth = int(gold[query])
        base_rank = gold_rank(base, truth)
        ranks["baseline"][i] = base_rank
        match = cached[query] == truth
        expected = int(np.flatnonzero(match)[0] + 1) if match.any() else cached.shape[1] + 1
        if min(base_rank, cached.shape[1] + 1) != expected:
            raise ValueError("Baseline replay disagrees with cached BM25 rank")
        per_query = {}
        for name, spec in variants.items():
            if name == "baseline":
                continue
            depth = spec["depth"]
            if spec["source"] == "predicted" and confidence[i, depth - 1] < spec["threshold"]:
                ranks[name][i] = base_rank
                continue
            node = int((labels if spec["source"] == "oracle" else predicted)[i, depth - 1])
            key = (spec["kind"], depth, node, spec.get("weight"))
            if key not in per_query:
                path = " > ".join(tree.levels[depth - 1][node])
                expanded = (append_path_scores(index, base, counts, path) if spec["kind"] == "append"
                            else base + spec["weight"] * category_score(depth, node))
                per_query[key] = gold_rank(expanded, truth)
            ranks[name][i] = per_query[key]
        if i >= ncal:
            spec = variants[selected_methods["oracle"]]
            if spec["kind"] == "baseline":
                control[i] = base_rank
            else:
                depth = spec["depth"]
                node = int(shuffled[i, depth - 1])
                path = " > ".join(tree.levels[depth - 1][node])
                changed = (append_path_scores(index, base, counts, path) if spec["kind"] == "append"
                           else base + spec["weight"] * category_score(depth, node))
                control[i] = gold_rank(changed, truth)
        if (i + 1) % config["log_every"] == 0:
            print(f"Scored {i + 1}/{len(queries)} | elapsed {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    write_json(output / "query_ids.json", [rows[int(q)]["query_id"] for q in queries])
    np.savez_compressed(output / "ranks.npz", **ranks, oracle_recipe_shuffled_path=control,
                        query_indices=queries, calibration_count=np.asarray(ncal), category_truth=labels,
                        category_prediction=predicted, category_confidence=confidence)
    portions = {"calibration": np.arange(ncal), "evaluation": np.arange(ncal, len(queries))}
    metrics = {portion: {name: rank_metrics(values[ids], max_cutoff=200) for name, values in ranks.items()}
               for portion, ids in portions.items()}
    evaluation = portions["evaluation"]
    result = {"status": "complete", "config": config, "selected_on_calibration": selected_methods,
              "metrics": metrics,
              "selected_evaluation": {source: {"method": name, "recipe": variants[name],
                   "metrics": metrics["evaluation"][name],
                   "paired_vs_baseline": paired_comparison(ranks[name][evaluation], ranks["baseline"][evaluation],
                                                            config["seed"], config["bootstrap_samples"])}
                   for source, name in selected_methods.items()},
              "shuffled_control": rank_metrics(control[evaluation], max_cutoff=200),
              "category_prediction_accuracy": {name: (predicted[ids] == labels[ids]).mean(0).tolist()
                                                for name, ids in portions.items()},
              "baseline_replay_verified_queries": len(queries), "catalog_category_labels_used": False,
              "sources": {**sources, "bm25_summary_sha256": file_sha256(reference / "summary.json"),
                   "encoder_manifest_sha256": file_sha256(encoder / "encoder_artifacts.json"),
                   "category_head_sha256": lora_artifacts["category_head.pt"], "split_sha256": lora_artifacts["splits.json"]},
              "code_sha256": {Path(__file__).name: file_sha256(__file__), "bm25.py": file_sha256(Path(__file__).with_name("bm25.py"))},
              "seconds": time.perf_counter() - started,
              "scope": "Query-only BM25 expansion; 1000/1000 by default from existing validation/outer development partitions. Oracle uses gold query paths. Predicted paths use the existing review-only auxiliary head, with no head-training query overlap. All labels have prior development exposure; this is not an independent final holdout."}
    write_json(output / "summary.json", result)
    return result
