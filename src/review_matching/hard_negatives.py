"""Hash-verified, category-aware offline mining for LoRA continuation.

Only the enlarged training set supplies category labels. The complete catalog
remains searchable, including products whose category is unknown to this miner.
No encoder training or category predictions are performed here.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import time

import numpy as np
import torch

from .data_contract import current_data_identity
from .dense import validate_vectors
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256
from .lora_data import load_training_sources
from .lora_model import retrieval_scores
from .ltr_data import make_splits
from .paths import PROJECT_ROOT


POOL_NAMES = ("same_path", "global_dense", "bm25")
SCHEMA = "category_hard_negative_pool_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_config(config):
    require(config["split_policy"] == "merge_outer_preserve_valid", "Unsupported split policy")
    require(type(config["seed"]) is int and config["seed"] >= 0, "Invalid seed")
    require(config["aggregation"] in {"top2", "top3", "top4", "top5", "max", "mean"},
            "Unsupported aggregation")
    for key in ("pool_depths", "sampling"):
        require(set(config[key]) == set(POOL_NAMES), "Unexpected pool names")
        require(all(type(v) is int and v > 0 for v in config[key].values()), "Invalid pool size")
    require(all(config["sampling"][p] <= config["pool_depths"][p] for p in POOL_NAMES),
            "Sampling count exceeds pool depth")
    runtime = config["runtime"]
    require(runtime["device"] == "cpu", "This offline miner uses CPU float32")
    require(all(type(runtime[k]) is int and runtime[k] > 0
                for k in ("cpu_threads", "batch_size", "progress_every")), "Invalid runtime settings")
    require(np.isfinite(config["validation"]["unit_norm_atol"])
            and config["validation"]["unit_norm_atol"] > 0, "Invalid norm tolerance")
    require(all(type(k) is int and k > 0 for k in config["validation"]["cutoffs"]), "Invalid cutoffs")


def enlarged_split(source_split, gold):
    """Keep the previous validation product groups; move the old outer into train."""
    all_rows = [int(q) for name in ("train", "valid", "test") for q in source_split[name]]
    require(sorted(all_rows) == list(range(len(gold))), "Source split must partition all queries")
    split = {"train": sorted(source_split["train"] + source_split["test"]),
             "valid": list(source_split["valid"]), "test": []}
    require(not set(gold[split["train"]]) & set(gold[split["valid"]]),
            "Training and validation product groups overlap")
    return split


def training_path_map(queries, train_rows, gold, tree, catalog_size):
    """Unlabeled/validation catalog products stay -1; never read held-out paths."""
    labels = tree.labels([queries[q]["category_path"] for q in train_rows]).numpy()
    product_paths = np.full(catalog_size, -1, dtype=np.int32)
    for q, path_id in zip(train_rows, labels[:, -1]):
        product = int(gold[q])
        require(product_paths[product] in (-1, int(path_id)), "Inconsistent product category labels")
        product_paths[product] = path_id
    groups = {int(p): np.flatnonzero(product_paths == p)
              for p in np.unique(product_paths) if p >= 0}
    return product_paths, labels, groups


def ranked_pools(scores, gold, same_path_products, bm25_indices, depths):
    """One [C] score row -> three ordered pools plus full-catalog ranks.

    Stable sorting breaks ties by original catalog position, matching retrieval.
    BM25 order is retained; its gold and duplicate IDs are removed, without fill.
    """
    require(scores.ndim == 1 and np.isfinite(scores).all(), "Non-finite/invalid mining scores")
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int32)
    same = np.asarray(same_path_products, dtype=np.int64)
    same = same[same != gold]
    require(len(np.unique(same)) == len(same), "Duplicate same-path candidates")
    same = same[np.argsort(ranks[same], kind="stable")][:depths["same_path"]]
    global_ids = order[order != gold][:depths["global_dense"]]
    bm, bm_ranks, seen = [], [], {int(gold)}
    for rank, item in enumerate(bm25_indices[:depths["bm25"]], 1):
        item = int(item)
        require(0 <= item < len(scores), "BM25 candidate outside catalog")
        if item not in seen:
            bm.append(item)
            bm_ranks.append(rank)
            seen.add(item)
    pools = {"same_path": same, "global_dense": global_ids, "bm25": np.asarray(bm, dtype=np.int64)}
    source_ranks = {"same_path": np.arange(1, len(same) + 1),
                    "global_dense": ranks[global_ids], "bm25": np.asarray(bm_ranks)}
    return pools, source_ranks, ranks


def sample_row(pools, counts, gold, query, epoch, seed, sampling):
    """Gold then 4/2/1 (configurable), with cross-source dedup and no random fill."""
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Epoch must be a nonnegative integer")
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, int(query)]))
    chosen = [int(gold)]
    for name in POOL_NAMES:
        candidates = [int(x) for x in pools[name][:counts[name]] if int(x) not in chosen]
        require(len(set(candidates)) == len(candidates), "Duplicate pool entries")
        need = sampling[name]
        require(len(candidates) >= need, f"Insufficient {name} candidates after deduplication")
        chosen.extend(rng.choice(candidates, need, replace=False).tolist())
    return chosen


def load_inputs(config):
    catalog, queries, tree, gold, sources = load_training_sources()
    source = resolve(config["source_run"])
    export = resolve(config["embedding_run"])
    bm_folder = resolve(config["bm25_run"])
    run, source_config = read_json(source / "run.json"), read_json(source / "config.json")
    require(run["status"] == "complete" and not run["smoke"], "Need a completed full source run")
    artifacts = read_json(source / "artifacts.json")["artifact_sha256"]
    selected = {k: artifacts[k] for k in ("best.pt", "splits.json", "config.json", "run.json", "taxonomy.json")}
    check_hashes(source, selected)
    split_cfg = source_config["split"]
    original_split = read_json(source / "splits.json")
    expected = make_splits(gold, split_cfg["folds"], split_cfg["validation_fraction"],
                           split_cfg["seed"])[split_cfg["fold"]]
    require(original_split == expected, "Source split no longer matches canonical data")
    require(read_json(source / "taxonomy.json") == tree.description(), "Source taxonomy changed")
    split = enlarged_split(original_split, gold)
    meta = read_json(export / "summary.json")
    exported = read_json(export / "encoder_artifacts.json")
    require(meta["status"] == "complete" and exported["status"] == "verified" and exported["full"],
            "Incomplete embedding export")
    require(meta["training_run"] == source.name and meta["adapter_best_sha256"] == selected["best.pt"]
            and meta["run_id"] == exported["run_id"] == export.name, "Embedding/checkpoint mismatch")
    identity = current_data_identity(verify_files=True)
    require(meta["input_data"] == exported["input_data"] == identity, "Embedding/preprocessing mismatch")
    require(meta["config"]["normalize"] and meta["config"]["query_mode"] == "per_review",
            "Need normalized per-review embeddings")
    names = ("summary.json", "config.json", "catalog/ids.json", "catalog/products.npy",
             "train_gold/ids.json", "train_gold/reviews.npy")
    check_hashes(export, {k: exported["artifact_sha256"][k] for k in names})
    catalog_ids, query_ids = [r["item_id"] for r in catalog], [r["query_id"] for r in queries]
    for name, ids, digest in (("catalog", catalog_ids, sources["catalog"]),
                              ("train_gold", query_ids, sources["train_gold"])):
        require(read_json(export / name / "ids.json") == ids, "Embedding ID order mismatch")
        require(meta["datasets"][name] == {"encoded_rows": len(ids), "source_sha256": digest},
                "Embedding source mismatch")
    products = np.load(export / "catalog/products.npy", mmap_mode="r", allow_pickle=False)
    reviews = np.load(export / "train_gold/reviews.npy", mmap_mode="r", allow_pickle=False)
    dim = products.shape[-1]
    atol = config["validation"]["unit_norm_atol"]
    validate_vectors(products, (len(catalog), dim), atol)
    validate_vectors(reviews, (len(queries), 5, dim), atol)
    bm_meta = read_json(bm_folder / "summary.json")
    require(bm_meta["status"] == "complete" and bm_meta["catalog_source_sha256"] == sources["catalog"]
            and bm_meta["datasets"]["train_gold"]["source_sha256"] == sources["train_gold"],
            "BM25 source mismatch")
    bm_names = ("catalog_ids.json", "train_gold/query_ids.json", "train_gold/top_indices.npy",
                "train_gold/top_scores.npy")
    check_hashes(bm_folder, {k: bm_meta["artifact_sha256"][k] for k in bm_names})
    require(read_json(bm_folder / bm_names[0]) == catalog_ids
            and read_json(bm_folder / bm_names[1]) == query_ids, "BM25 ID order mismatch")
    bm_indices = np.load(bm_folder / bm_names[2], mmap_mode="r", allow_pickle=False)
    bm_scores = np.load(bm_folder / bm_names[3], mmap_mode="r", allow_pickle=False)
    require(bm_indices.shape == bm_scores.shape and bm_indices.shape[0] == len(queries)
            and bm_indices.shape[1] >= config["pool_depths"]["bm25"], "BM25 pool depth unavailable")
    require(np.isfinite(bm_scores).all(), "Non-finite BM25 scores")
    provenance = {"input_data": identity, "source_checkpoint_sha256": selected["best.pt"],
                  "source_best_epoch": run["best_epoch"], "source_run_artifacts": selected,
                  "embedding_manifest_sha256": file_sha256(export / "encoder_artifacts.json"),
                  "embedding_artifacts": {k: exported["artifact_sha256"][k] for k in names},
                  "bm25_summary_sha256": file_sha256(bm_folder / "summary.json"),
                  "bm25_artifacts": {k: bm_meta["artifact_sha256"][k] for k in bm_names},
                  "originals_verification": "all supplied originals checked by load_training_sources",
                  "embedding_shapes": {"products": list(products.shape), "reviews": list(reviews.shape)}}
    return (catalog_ids, query_ids, queries, tree, gold, sources, original_split, split,
            products, reviews, bm_indices, bm_scores, provenance)


def describe(values):
    values = np.asarray(values)
    return {"count": int(values.size), "mean": float(values.mean()),
            **{key: float(v) for key, v in zip(("min", "p10", "median", "p90", "max"),
                                               np.quantile(values, [0, .1, .5, .9, 1]))}}


@torch.inference_mode()
def build_pools(config):
    validate_config(config)
    output = resolve(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"Choose a new output_dir; refusing to overwrite {output}")
    started = time.perf_counter()
    torch.set_num_threads(config["runtime"]["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    print(json.dumps({"phase": "verifying_inputs"}), flush=True)
    (catalog_ids, query_ids, queries, tree, gold, sources, original_split, split,
     products, reviews, bm_indices, bm_scores, provenance) = load_inputs(config)
    rows = np.asarray(split["train"], dtype=np.int64)
    paths, labels, groups = training_path_map(queries, rows, gold, tree, len(catalog_ids))
    require(all(len(groups[int(p)]) - 1 >= config["sampling"]["same_path"] for p in labels[:, -1]),
            "A training path has too few distinct same-path negatives")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    write_json(output / "splits.json", split)
    write_json(output / "source_splits.json", original_split)
    write_json(output / "taxonomy.json", tree.description())
    write_json(output / "catalog_ids.json", catalog_ids)
    write_json(output / "query_ids.json", query_ids)
    write_json(output / "train_query_ids.json", [query_ids[q] for q in rows])
    write_json(output / "provenance.json", provenance)
    np.save(output / "train_query_indices.npy", rows)
    np.save(output / "train_gold.npy", gold[rows].astype(np.int32))
    np.save(output / "train_categories.npy", labels)
    np.save(output / "product_path_ids.npy", paths)
    # Mark partial work clearly; only a final complete manifest can be loaded.
    write_json(output / "manifest.json", {"schema": SCHEMA, "status": "mining", "config": config})
    storage = {}
    for name, depth in config["pool_depths"].items():
        for key, dtype, fill in (("indices", np.int32, -1), ("dense_scores", np.float32, 0),
                                 ("dense_ranks", np.int32, 0), ("source_ranks", np.int32, 0)):
            arr = np.lib.format.open_memmap(output / f"{name}_{key}.npy", mode="w+", dtype=dtype,
                                            shape=(len(rows), depth))
            arr[:] = fill
            storage[name + "_" + key] = arr
        storage[name + "_counts"] = np.zeros(len(rows), dtype=np.int32)
    bm_values = np.zeros((len(rows), config["pool_depths"]["bm25"]), dtype=np.float64)
    gold_scores, gold_ranks = np.empty(len(rows), np.float32), np.empty(len(rows), np.int32)
    products_t = torch.from_numpy(np.array(products, copy=True))
    batch_size = config["runtime"]["batch_size"]
    next_progress = config["runtime"]["progress_every"]
    mining_started = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        # [B,5,D] x [C,D] -> [B,C]; exactly the training aggregation, no encoder forward.
        values = retrieval_scores(torch.from_numpy(np.array(reviews[batch], copy=True)),
                                  products_t, config["aggregation"]).numpy()
        for j, q in enumerate(batch):
            pos = start + j
            score = values[j]
            pools, source_ranks, ranks = ranked_pools(score, int(gold[q]), groups[int(labels[pos, -1])],
                                                     bm_indices[q], config["pool_depths"])
            gold_scores[pos], gold_ranks[pos] = score[gold[q]], ranks[gold[q]]
            for name, ids in pools.items():
                count = len(ids)
                storage[name + "_counts"][pos] = count
                storage[name + "_indices"][pos, :count] = ids
                storage[name + "_dense_scores"][pos, :count] = score[ids]
                storage[name + "_dense_ranks"][pos, :count] = ranks[ids]
                storage[name + "_source_ranks"][pos, :count] = source_ranks[name]
            count = len(pools["bm25"])
            bm_values[pos, :count] = bm_scores[q, source_ranks["bm25"] - 1]
        done = start + len(batch)
        if done >= next_progress or done == len(rows):
            elapsed = time.perf_counter() - mining_started
            print(json.dumps({"phase": "mining", "queries": done, "total": len(rows),
                              "seconds": round(elapsed, 2), "queries_per_second": round(done / elapsed, 2)}), flush=True)
            next_progress = done + config["runtime"]["progress_every"]
    for name, arr in storage.items():
        if isinstance(arr, np.memmap):
            arr.flush()
        else:
            np.save(output / (name + ".npy"), arr)
    np.save(output / "bm25_source_scores.npy", bm_values)
    np.save(output / "gold_dense_scores.npy", gold_scores)
    np.save(output / "gold_dense_ranks.npy", gold_ranks)
    manifest = {"schema": SCHEMA, "status": "complete", "config": config, "sources": sources,
                "provenance": provenance, "counts": {"train": len(rows), "valid": len(split["valid"]),
                  "test": 0, "catalog": len(catalog_ids), "known_category_products": int((paths >= 0).sum())},
                "runtime": {"torch": torch.__version__, "numpy": np.__version__, "device": "cpu",
                            "dtype": "float32", "mining_seconds": time.perf_counter() - mining_started},
                "padding": {"indices": -1, "scores_and_ranks": 0, "use_counts": True},
                "rank_definition": {"dense_ranks": "1-based in complete catalog including gold",
                  "same_path_source_ranks": "1-based among same-path negatives",
                  "bm25_source_ranks": "original BM25 rank including gold"},
                "sampling": "source order same_path/global_dense/bm25; unique; no random fallback",
                "scope": "Training-only mining diagnostics; original outer is now training, not holdout",
                "created_at_utc": datetime.now(timezone.utc).isoformat()}
    # Preserve executable source beside each independent artifact set.
    for rel in ("src/review_matching/hard_negatives.py", "src/review_matching/lora_model.py",
                "src/review_matching/ltr_data.py", "scripts/hard_negatives.py"):
        target = output / "code" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / rel, target)
    manifest["artifact_sha256"] = {p.relative_to(output).as_posix(): file_sha256(p)
                                    for p in sorted(output.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    write_json(output / "manifest.json", manifest)
    with HardNegativePool(output) as pool:
        validation = pool.verify()
        diagnostics = pool.diagnostics(original_split)
        samples = np.asarray([pool.sample(int(q), 0) for q in rows], dtype=np.int32)
    write_json(output / "validation.json", validation)
    write_json(output / "diagnostics.json", diagnostics)
    np.save(output / "sampled_epoch0_indices.npy", samples)
    manifest["seconds"] = time.perf_counter() - started
    manifest["artifact_sha256"].update({name: file_sha256(output / name) for name in
                                       ("validation.json", "diagnostics.json", "sampled_epoch0_indices.npy")})
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"phase": "complete", "output_dir": str(output), "seconds": manifest["seconds"]}), flush=True)
    return {"output_dir": str(output), "counts": manifest["counts"], "validation": validation}


class HardNegativePool:
    """Portable pool reader/sampler. Training must re-encode sampled texts for gradients."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = read_json(self.directory / "manifest.json")
        require(self.manifest.get("schema") == SCHEMA and self.manifest.get("status") == "complete",
                "Incomplete/unsupported hard-negative pool")
        check_hashes(self.directory, self.manifest["artifact_sha256"])
        self.config = read_json(self.directory / "config.json")
        require(self.config == self.manifest["config"], "Pool config mismatch")
        validate_config(self.config)
        self._arrays = {}
        self.splits = read_json(self.directory / "splits.json")
        self.rows = self.array("train_query_indices")
        self.gold = self.array("train_gold")
        self.categories = self.array("train_categories")
        self.product_paths = self.array("product_path_ids")
        self.pools = {p: self.array(p + "_indices") for p in POOL_NAMES}
        self.counts = {p: self.array(p + "_counts") for p in POOL_NAMES}
        self.positions = {int(q): i for i, q in enumerate(self.rows)}

    def array(self, name):
        if name not in self._arrays:
            self._arrays[name] = np.load(self.directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        return self._arrays[name]

    def close(self):
        # Windows keeps mapped files locked until the mappings are explicitly closed.
        for array in self._arrays.values():
            array._mmap.close()
        self._arrays.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def sample(self, query, epoch):
        pos = self.positions[int(query)]  # validation rows are rejected, even if embeddings exist.
        return sample_row({p: self.pools[p][pos] for p in POOL_NAMES},
                          {p: int(self.counts[p][pos]) for p in POOL_NAMES}, self.gold[pos], query, epoch,
                          self.config["seed"], self.config["sampling"])

    def verify(self):
        n, c = len(self.rows), len(self.product_paths)
        require(self.rows.tolist() == self.splits["train"], "Pool/train split row order differs")
        require(len(self.positions) == n and not set(self.rows) & set(self.splits["valid"]),
                "Duplicate rows or validation queries in pool")
        require(self.gold.shape == (n,) and self.categories.shape == (n, 4), "Invalid label shapes")
        require((self.gold >= 0).all() and (self.gold < c).all(), "Invalid gold indices")
        require(np.array_equal(np.flatnonzero(self.product_paths >= 0), np.unique(self.gold)),
                "Category map must contain training products only")
        require(np.array_equal(self.product_paths[self.gold], self.categories[:, -1]), "Path map/target mismatch")
        changed = 0
        for p in POOL_NAMES:
            require(self.pools[p].shape == (n, self.config["pool_depths"][p])
                    and self.counts[p].shape == (n,), "Invalid pool shape")
            scores = self.array(p + "_dense_scores")
            ranks = self.array(p + "_dense_ranks")
            source_ranks = self.array(p + "_source_ranks")
            require(scores.shape == ranks.shape == source_ranks.shape == self.pools[p].shape,
                    "Candidate metadata shape mismatch")
            require(np.isfinite(scores).all(), "Non-finite candidate scores")
            for i in range(n):
                count = int(self.counts[p][i])
                require(self.config["sampling"][p] <= count <= self.pools[p].shape[1], "Insufficient pool")
                ids = self.pools[p][i, :count]
                require((ids >= 0).all() and (ids < c).all() and len(set(ids.tolist())) == count
                        and self.gold[i] not in ids, "Invalid/duplicate/gold candidate in pool")
                require((self.pools[p][i, count:] == -1).all(), "Bad index padding")
                require((ranks[i, :count] >= 1).all() and (ranks[i, :count] <= c).all()
                        and (source_ranks[i, :count] >= 1).all(), "Invalid candidate rank")
                require((ranks[i, count:] == 0).all() and (source_ranks[i, count:] == 0).all()
                        and (scores[i, count:] == 0).all(), "Bad metadata padding")
                if p == "same_path":
                    require((self.product_paths[ids] == self.categories[i, -1]).all(),
                            "Same-path candidate has wrong/unknown path")
                if p != "bm25":
                    require((np.diff(ranks[i, :count]) > 0).all(), "Dense pool order is not ranked")
                else:
                    require((np.diff(source_ranks[i, :count]) > 0).all(), "BM25 rank order changed")
        for i, q in enumerate(self.rows):
            a, b = self.sample(int(q), 0), self.sample(int(q), 1)
            require(a == self.sample(int(q), 0), "Nondeterministic sampling")
            require(len(a) == 1 + sum(self.config["sampling"].values()) and len(set(a)) == len(a)
                    and a[0] == self.gold[i], "Invalid sampled candidate list")
            changed += a != b
        return {"status": "passed", "queries_checked": n,
                "candidate_counts": {p: describe(self.counts[p]) for p in POOL_NAMES},
                "epoch_changed_samples": changed, "same_path_labels": "training products only",
                "random_fallbacks": 0, "validation_queries_in_training_pool": 0}

    def diagnostics(self, original_split):
        truth = self.array("gold_dense_scores")
        ranks = self.array("gold_dense_ranks")
        all_scores = {p: self.array(p + "_dense_scores") for p in POOL_NAMES}
        result = {"scope": self.manifest["scope"], "groups": {}}
        for name, selected in (("all_training", self.rows), ("previous_train", original_split["train"]),
                               ("added_outer", original_split["test"])):
            positions = np.asarray([self.positions[int(q)] for q in selected], dtype=np.int64)
            group = {"queries": len(positions), "gold_dense_rank": describe(ranks[positions]),
                     "retrieval_diagnostic": {f"recall@{k}": float((ranks[positions] <= k).mean())
                                               for k in self.config["validation"]["cutoffs"]}, "pools": {}}
            for p in POOL_NAMES:
                scores = all_scores[p][positions]
                mask = np.arange(scores.shape[1])[None, :] < self.counts[p][positions, None]
                margins = (scores - truth[positions, None])[mask]
                ids = self.pools[p][positions]
                candidate_paths = self.product_paths[np.maximum(ids, 0)]
                same = candidate_paths == self.categories[positions, -1, None]
                group["pools"][p] = {"negative_minus_gold_score": describe(margins),
                  "higher_than_gold_fraction": float((margins > 0).mean()),
                  "known_same_path_fraction": float(same[mask].mean()),
                  "unknown_path_fraction": float((candidate_paths[mask] < 0).mean())}
            overlap = []
            for pos in positions:
                dense = set(self.pools["global_dense"][pos, :self.counts["global_dense"][pos]].tolist())
                bm = set(self.pools["bm25"][pos, :self.counts["bm25"][pos]].tolist())
                overlap.append(len(dense & bm))
            group["global_dense_bm25_overlap"] = describe(overlap)
            result["groups"][name] = group
        return result
