"""Label-free hybrid candidates and reusable, hash-verified frozen LTR features."""

from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from .bm25 import BM25Config, BM25Index, deterministic_top_k, review_query
from .dense import validate_vectors
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256, load_source
from .paths import PROJECT_ROOT
from .data_contract import current_data_identity


FEATURE_NAMES = [*(f"cosine_sorted_{i}" for i in range(1, 6)),
                 "cosine_mean", "cosine_std", "dense_top2", "dense_top3",
                 "gap_1_2", "gap_1_5", "bm25", "bm25_log1p", "bm25_query_max",
                 "dense_reciprocal_rank", "bm25_reciprocal_rank",
                 "in_dense", "in_bm25", "rrf"]


def digest_json(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def verify_originals():
    manifest = read_json(PROJECT_ROOT / "data/source_manifest.json")
    for entry in manifest["files"]:
        path = PROJECT_ROOT / entry["path"]
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise ValueError("Original differs from source manifest: " + entry["path"])
    return len(manifest["files"])


def resolve_encoder_config(config):
    config = dict(config)
    if "encoder_manifest" in config:
        path = resolve(config["encoder_run"]) / config["encoder_manifest"]
        if not path.is_file():
            raise ValueError(
                f"Processed encoder artifacts missing at {path}. Generate compatible embeddings with "
                "scripts/encode.py --config <encoder-config> --full --run-id <encoder-run>, "
                "then set encoder_run to that run in the LTR config."
            )
        manifest = read_json(path)
        if manifest.get("status") != "verified" or not manifest.get("full"):
            raise ValueError("LTR requires a complete processed-data encoder run")
        config["encoder_sha256"] = manifest["artifact_sha256"]
    return config


def require_current_cache(summary):
    if "input_data" not in summary:
        raise ValueError("Legacy cache has no canonical data provenance; re-encode processed data and rebuild LTR candidates")
    if summary["input_data"] != current_data_identity(verify_files=True):
        raise ValueError("LTR cache data differs from current processed inputs; rebuild candidates")


def load_embeddings(config, dataset):
    config = resolve_encoder_config(config)
    verify_originals()
    folder = resolve(config["encoder_run"])
    meta = read_json(folder / "summary.json")
    if (meta["status"] != "complete" or meta["config"]["query_mode"] != "per_review"
            or not meta["config"]["normalize"]):
        raise ValueError("Complete normalized per-review encoder run required")
    catalog, catalog_hash = load_source("catalog")
    rows, query_hash = load_source(dataset)
    ids = [r["item_id"] for r in catalog]
    qids = [r["query_id"] for r in rows]
    for name, expected, source_hash in (("catalog", ids, catalog_hash), (dataset, qids, query_hash)):
        if (read_json(folder / name / "ids.json") != expected
                or meta["datasets"][name]["source_sha256"] != source_hash
                or meta["datasets"][name]["encoded_rows"] != len(expected)):
            raise ValueError("Encoder source/order/full coverage mismatch: re-encode the canonical processed dataset; raw vectors cannot be reused")
    products = np.load(folder / "catalog/products.npy", mmap_mode="r", allow_pickle=False)
    reviews = np.load(folder / dataset / "reviews.npy", mmap_mode="r", allow_pickle=False)
    validate_vectors(products, (len(ids), products.shape[-1]), config["unit_norm_atol"])
    validate_vectors(reviews, (len(qids), 5, products.shape[-1]), config["unit_norm_atol"])
    # Portable expected hashes avoid depending on a machine-local import manifest on AWS.
    expected = config["encoder_sha256"]
    required = ["summary.json", "catalog/products.npy", "catalog/ids.json",
                dataset + "/reviews.npy", dataset + "/ids.json"]
    if any(name not in expected for name in required):
        raise ValueError("Missing encoder provenance hashes in candidate configuration")
    check_hashes(folder, {name: expected[name] for name in required})
    return catalog, rows, products, reviews, ids, qids


def candidate_features(individual, bm25_scores, dense_depth, bm25_depth, rrf_k):
    """[5,C], [C] -> catalog-sorted candidate IDs and [K,F], without labels.

    BM25 is evaluated on ALL candidates, including those outside its top list.
    Reciprocal ranks and membership use the explicitly truncated retrieval lists.
    """
    ordered = np.sort(individual, axis=0)[::-1]
    dense = ordered[:2].mean(axis=0)
    dt = deterministic_top_k(dense, dense_depth)
    bt = deterministic_top_k(bm25_scores, bm25_depth)
    candidates = np.union1d(dt, bt).astype(np.int32)
    dr, br = np.zeros(len(dense)), np.zeros(len(dense))
    dr[dt], br[bt] = np.arange(1, len(dt) + 1), np.arange(1, len(bt) + 1)
    dr, br = dr[candidates], br[candidates]
    drec, brec = np.divide(1., dr, out=np.zeros_like(dr), where=dr > 0), np.divide(1., br, out=np.zeros_like(br), where=br > 0)
    rrf = np.where(dr > 0, 1. / (rrf_k + dr), 0) + np.where(br > 0, 1. / (rrf_k + br), 0)
    cos = ordered[:, candidates].T
    lexical = bm25_scores[candidates]
    denominator = float(bm25_scores.max())
    values = np.column_stack((cos, cos.mean(1), cos.std(1), cos[:, :2].mean(1),
        cos[:, :3].mean(1), cos[:, 0] - cos[:, 1], cos[:, 0] - cos[:, 4],
        lexical, np.log1p(lexical), lexical / denominator if denominator > 0 else lexical,
        drec, brec, dr > 0, br > 0, rrf)).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite LTR features")
    return candidates, values, dt, bt


def build_cache(config, output, dataset, limit=None):
    started = time.perf_counter()
    config = resolve_encoder_config(config)
    catalog, rows, products, reviews, ids, qids = load_embeddings(config, dataset)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows, reviews, qids = rows[:limit], reviews[:limit], qids[:limit]
    for key in ("dense_depth", "bm25_depth"):
        if not 10 <= config[key] <= len(catalog):
            raise ValueError("Candidate depths must be between 10 and catalog size")
    if config["rrf_k"] <= 0 or config["batch_size"] < 1:
        raise ValueError("Invalid retrieval configuration")
    bmconfig = BM25Config.load(resolve(config["bm25_config"]))
    index = BM25Index(catalog, replace(bmconfig, top_k=config["bm25_depth"]))
    del catalog
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(config["cpu_threads"])
    # Candidate construction stays float32, even when head training uses AMP.
    torch.backends.cuda.matmul.allow_tf32 = False
    tensor_products = torch.tensor(np.asarray(products), device=device)
    np.save(output / "products.npy", products, allow_pickle=False)
    np.save(output / "reviews.npy", reviews, allow_pickle=False)
    write_json(output / "catalog_ids.json", ids)
    write_json(output / "query_ids.json", qids)
    positions = {item: i for i, item in enumerate(ids)}
    gold = np.array([positions[r["item_id"]] for r in rows], np.int32) if dataset == "train_gold" else np.full(len(rows), -1, np.int32)
    targets = np.full(len(rows), -1, np.int32)
    offsets = [0]
    baselines = {name: np.full(len(rows), len(ids) + 1, np.int32) for name in ("dense", "bm25", "rrf")}
    with (output / "features.bin").open("wb") as feature_file, (output / "candidates.bin").open("wb") as candidate_file:
        for start in range(0, len(rows), config["batch_size"]):
            batch = torch.tensor(np.asarray(reviews[start:start + config["batch_size"]]), device=device)
            with torch.inference_mode():
                individual = (batch.reshape(-1, products.shape[1]) @ tensor_products.T).reshape(len(batch), 5, -1).cpu().numpy()
            for local, row in enumerate(rows[start:start + len(batch)]):
                qi = start + local
                lexical, _ = index.score(review_query(row, bmconfig.review_separator), [r["text"] for r in row["reviews"]])
                candidates, features, dt, bt = candidate_features(individual[local], lexical, config["dense_depth"], config["bm25_depth"], config["rrf_k"])
                candidates.astype("<i4").tofile(candidate_file)
                features.astype("<f4").tofile(feature_file)
                offsets.append(offsets[-1] + len(candidates))
                found = np.flatnonzero(candidates == gold[qi])
                if len(found):
                    targets[qi] = found[0]
                for name, ranking in (("dense", dt), ("bm25", bt), ("rrf", candidates[deterministic_top_k(features[:, -1], min(10, len(candidates)))])):
                    match = np.flatnonzero(ranking == gold[qi])
                    if len(match):
                        baselines[name][qi] = int(match[0]) + 1
            if start == 0 or (start + len(batch)) % config["progress_every"] < len(batch):
                print(json.dumps({"stage": "candidates", "dataset": dataset, "queries": start + len(batch), "pairs": offsets[-1]}), flush=True)
    np.save(output / "offsets.npy", np.array(offsets, np.int64), allow_pickle=False)
    np.save(output / "targets.npy", targets, allow_pickle=False)
    np.save(output / "gold.npy", gold, allow_pickle=False)
    for name, ranks in baselines.items():
        np.save(output / (name + "_ranks.npy"), ranks, allow_pickle=False)
    identity = current_data_identity()
    signature = {"features": FEATURE_NAMES, "encoder_sha256": config["encoder_sha256"], "input_data":identity,
                 "bm25": bmconfig.to_dict(), "dense_depth": config["dense_depth"],
                 "bm25_depth": config["bm25_depth"], "rrf_k": config["rrf_k"],
                 "feature_code_sha256": file_sha256(Path(__file__)),
                 "bm25_code_sha256": file_sha256(PROJECT_ROOT / "src/review_matching/bm25.py")}
    counts = np.diff(offsets)
    summary = {"status": "complete", "kind": "ltr_cache", "dataset": dataset, "queries": len(rows),
               "catalog_size": len(ids), "pairs": offsets[-1], "feature_names": FEATURE_NAMES,
               "signature": digest_json(signature), "signature_inputs": signature,
               "full": limit is None, "config": config, "device": device, "input_data":identity,
               "candidate_mean": float(counts.mean()), "candidate_max": int(counts.max()),
               "candidate_recall": float((targets >= 0).mean()) if dataset == "train_gold" else None,
               "seconds": time.perf_counter() - started,
               "artifact_sha256": {p.name: file_sha256(p) for p in output.iterdir() if p.is_file() and p.name != "summary.json"}}
    write_json(output / "summary.json", summary)
    return summary


class CandidateCache:
    def __init__(self, path, verify=True):
        self.path = resolve(path)
        self.summary = read_json(self.path / "summary.json")
        if self.summary["status"] != "complete" or self.summary["kind"] != "ltr_cache":
            raise ValueError("Complete LTR cache required")
        if verify:
            check_hashes(self.path, self.summary["artifact_sha256"])
        if self.summary["feature_names"] != FEATURE_NAMES:
            raise ValueError("Feature schema mismatch")
        self.offsets = np.load(self.path / "offsets.npy", allow_pickle=False)
        self.targets = np.load(self.path / "targets.npy", allow_pickle=False)
        self.gold = np.load(self.path / "gold.npy", allow_pickle=False)
        self.features = np.memmap(self.path / "features.bin", mode="r", dtype="<f4", shape=(self.summary["pairs"], len(FEATURE_NAMES)))
        self.candidates = np.memmap(self.path / "candidates.bin", mode="r", dtype="<i4", shape=(self.summary["pairs"],))
        self.products = np.load(self.path / "products.npy", mmap_mode="r", allow_pickle=False)
        self.reviews = np.load(self.path / "reviews.npy", mmap_mode="r", allow_pickle=False)
        self.query_ids = read_json(self.path / "query_ids.json")
        self.catalog_ids = read_json(self.path / "catalog_ids.json")
        n = len(self.targets)
        counts = np.diff(self.offsets)
        if (len(self.offsets) != n + 1 or self.offsets[0] != 0 or self.offsets[-1] != len(self.features)
                or (counts < 10).any() or len(self.query_ids) != n or len(set(self.query_ids)) != n
                or len(self.reviews) != n or (self.targets < -1).any() or (self.targets >= counts).any()):
            raise ValueError("Invalid cache query boundaries")
        for q in range(n):
            a, b = self.offsets[q:q + 2]
            c = self.candidates[a:b]
            if (c[0] < 0 or c[-1] >= len(self.products) or (np.diff(c) <= 0).any()
                    or not np.isfinite(self.features[a:b]).all()):
                raise ValueError("Invalid cache candidates/features")
            found = np.flatnonzero(c == self.gold[q])
            if self.targets[q] != (int(found[0]) if len(found) else -1):
                raise ValueError("Candidate target alignment mismatch")

    def pair_rows(self, queries):
        return np.concatenate([np.arange(self.offsets[q], self.offsets[q + 1]) for q in queries])

    def baseline_ranks(self, name):
        return np.load(self.path / (name + "_ranks.npy"), allow_pickle=False)


def make_splits(gold, folds, validation_fraction, seed):
    """Group by gold product; outer labels never select epochs or hyperparameters."""
    unique = np.unique(gold)
    if folds < 2 or len(unique) < folds * 2 or not 0 < validation_fraction < 0.5:
        raise ValueError("Insufficient gold groups or invalid split configuration")
    rng = np.random.default_rng(seed)
    groups = rng.permutation(unique)
    outer = np.array_split(groups, folds)
    result = []
    for fold in range(folds):
        remaining = np.concatenate([part for i, part in enumerate(outer) if i != fold])
        remaining = np.random.default_rng(seed + fold + 1).permutation(remaining)
        count = max(1, round(len(remaining) * validation_fraction))
        result.append({"train": np.flatnonzero(np.isin(gold, remaining[count:])).tolist(),
                       "valid": np.flatnonzero(np.isin(gold, remaining[:count])).tolist(),
                       "test": np.flatnonzero(np.isin(gold, outer[fold])).tolist()})
    return result


def prediction_ranks(cache, queries, scores):
    """Flat query-major scores -> exact within-pool gold ranks; misses stay failures."""
    ranks, top = [], []
    cursor = 0
    for q in queries:
        a, b = cache.offsets[q:q + 2]
        values = scores[cursor:cursor + b - a]
        cursor += b - a
        order = np.lexsort((cache.candidates[a:b], -values))
        top.append(cache.candidates[a:b][order[:10]])
        target = cache.targets[q]
        ranks.append(int(np.flatnonzero(order == target)[0]) + 1 if target >= 0 else len(cache.catalog_ids) + 1)
    if cursor != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid prediction shape/values")
    return np.array(ranks, np.int32), np.array(top, np.int32)


def metrics(ranks):
    ranks = np.asarray(ranks)
    hit = ranks <= 10
    return {"queries": len(ranks), "recall@1": float((ranks <= 1).mean()),
            "recall@10": float(hit.mean()), "mrr@10": float(np.where(hit, 1. / ranks, 0).mean()),
            "ndcg@10": float(np.where(hit, 1. / np.log2(ranks + 1), 0).mean())}
