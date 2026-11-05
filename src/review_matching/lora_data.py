"""Portable, train-fold-only negative pools and deterministic list sampling."""

import json
from pathlib import Path

import numpy as np
import torch

from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256, load_source, product_text
from .encoder_gpu import verify_originals
from .ltr_data import digest_json, make_splits
from .lora_model import CategoryTree
from .paths import PROJECT_ROOT


def load_training_sources():
    verify_originals()
    catalog, catalog_hash = load_source("catalog")
    queries, query_hash = load_source("train_gold")
    taxonomy = PROJECT_ROOT / "data/raw/category_taxonomy.txt"
    tree = CategoryTree.from_text(taxonomy.read_text(encoding="utf-8-sig"))
    positions = {row["item_id"]: i for i, row in enumerate(catalog)}
    gold = np.asarray([positions[row["item_id"]] for row in queries], dtype=np.int64)
    return catalog, queries, tree, gold, {
        "catalog": catalog_hash, "train_gold": query_hash,
        "taxonomy": file_sha256(taxonomy)}


def preparation_settings(config):
    # Sampling counts can change without remaking label-free pools.
    mining = config["mining"]
    return {"split": config["split"], "mining": {key: mining[key] for key in
            ("dense_run", "bm25_run", "pool_depth")}}


def prepare_training(config):
    """Run locally once; the resulting small folder can be copied to AWS."""
    catalog, queries, tree, gold, sources = load_training_sources()
    cat_ids, query_ids = [r["item_id"] for r in catalog], [r["query_id"] for r in queries]
    split_cfg = config["split"]
    split = make_splits(gold, split_cfg["folds"], split_cfg["validation_fraction"],
                        split_cfg["seed"])[split_cfg["fold"]]
    pools, provenance = {}, {}
    for kind in ("dense", "bm25"):
        folder = resolve(config["mining"][kind + "_run"])
        summary = read_json(folder / "summary.json")
        if summary["status"] != "complete":
            raise ValueError("Incomplete negative mining run")
        names = (["catalog_ids.json", "query_ids.json", "gold_indices.npy", "top2/top_indices.npy"]
                 if kind == "dense" else ["catalog_ids.json", "train_gold/query_ids.json", "train_gold/top_indices.npy"])
        check_hashes(folder, {name: summary["artifact_sha256"][name] for name in names})
        if read_json(folder / names[0]) != cat_ids or read_json(folder / names[1]) != query_ids:
            raise ValueError("Mining source ID order differs")
        if kind == "bm25":
            if (summary["catalog_source_sha256"] != sources["catalog"] or
                    summary["datasets"]["train_gold"]["source_sha256"] != sources["train_gold"]):
                raise ValueError("BM25 source hashes differ")
        else:
            if not np.array_equal(np.load(folder / "gold_indices.npy", allow_pickle=False), gold):
                raise ValueError("Dense source gold IDs differ")
            encoder_meta = read_json(resolve(summary["config"]["encoder_run"]) / "summary.json")
            if file_sha256(resolve(summary["config"]["encoder_run"]) / "summary.json") != summary["input_validation"]["encoder_summary_sha256"]:
                raise ValueError("Dense encoder provenance differs")
            expected_encoder = read_json(resolve(config["encoder_config"]))
            if (encoder_meta["config"]["model_id"] != expected_encoder["model_id"] or
                    encoder_meta["resolved_model_revision"] != expected_encoder["revision"]):
                raise ValueError("Mining requires the configured frozen E5-large revision")
            for dataset in ("catalog", "train_gold"):
                if encoder_meta["datasets"][dataset]["source_sha256"] != sources[dataset]:
                    raise ValueError("Dense embedding source hashes differ")
        top = np.load(folder / names[-1], mmap_mode="r", allow_pickle=False)
        depth = config["mining"]["pool_depth"]
        if len(top) != len(queries) or depth > top.shape[1]:
            raise ValueError("Mining pool depth/full coverage unavailable")
        pools[kind] = np.asarray(top[split["train"], :depth], dtype=np.int32)
        if np.any(pools[kind] < 0) or np.any(pools[kind] >= len(catalog)):
            raise ValueError("Mining candidate outside catalog")
        provenance[kind] = {"summary_sha256": file_sha256(folder / "summary.json"),
                            "pool_sha256": summary["artifact_sha256"][names[-1]]}
    output = resolve(config["prepared_dir"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "splits.json", split)
    write_json(output / "taxonomy.json", tree.description())
    write_json(output / "catalog_ids.json", cat_ids)
    write_json(output / "query_ids.json", query_ids)
    # Category targets and mining rows are present ONLY for the training fold.
    np.save(output / "train_categories.npy", tree.labels([queries[q]["category_path"] for q in split["train"]]).numpy())
    np.save(output / "train_gold.npy", gold[split["train"]])
    for name, array in pools.items():
        np.save(output / (name + "_pool.npy"), array)
    manifest = {"status": "complete", "schema_version": 1, "sources": sources,
                "settings": preparation_settings(config), "mining_provenance": provenance,
                "counts": {key: len(value) for key, value in split.items()},
                "artifact_sha256": {p.name: file_sha256(p) for p in sorted(output.iterdir())}}
    write_json(output / "manifest.json", manifest)
    return manifest


class TrainingData:
    def __init__(self, config):
        self.config = config
        self.catalog, self.queries, self.tree, self.gold, sources = load_training_sources()
        path = resolve(config["prepared_dir"])
        self.manifest = read_json(path / "manifest.json")
        if (self.manifest["status"] != "complete" or self.manifest["sources"] != sources or
                self.manifest["settings"] != preparation_settings(config)):
            raise ValueError("Prepared data/config/source mismatch; use a new prepared directory")
        check_hashes(path, self.manifest["artifact_sha256"])
        self.identity = file_sha256(path / "manifest.json")
        self.splits = read_json(path / "splits.json")
        cfg = config["split"]
        expected = make_splits(self.gold, cfg["folds"], cfg["validation_fraction"], cfg["seed"])[cfg["fold"]]
        if self.splits != expected:
            raise ValueError("Prepared split does not match product-group split")
        if read_json(path / "taxonomy.json") != self.tree.description():
            raise ValueError("Category IDs changed")
        for name, actual in (("catalog", [r["item_id"] for r in self.catalog]),
                             ("query", [r["query_id"] for r in self.queries])):
            if read_json(path / (name + "_ids.json")) != actual:
                raise ValueError("Prepared ID order changed")
        self.train_position = {q: i for i, q in enumerate(self.splits["train"])}
        self.categories = np.load(path / "train_categories.npy", allow_pickle=False)
        self.pools = {name: np.load(path / (name + "_pool.npy"), allow_pickle=False) for name in ("dense", "bm25")}
        if not np.array_equal(np.load(path / "train_gold.npy", allow_pickle=False), self.gold[self.splits["train"]]):
            raise ValueError("Prepared positives changed")
        expected_labels = self.tree.labels([self.queries[q]["category_path"] for q in self.splits["train"]]).numpy()
        if not np.array_equal(expected_labels, self.categories):
            raise ValueError("Prepared training category targets changed")

    def sample(self, query, epoch):
        pos = self.train_position[query]  # rejects validation/test queries
        cfg = self.config["mining"]
        rng = np.random.default_rng(np.random.SeedSequence([self.config["seed"], epoch, int(query)]))
        chosen = [int(self.gold[query])]
        for name in ("dense", "bm25"):
            count = cfg[name + "_negatives"]
            pool = [int(x) for x in np.unique(self.pools[name][pos]) if x not in chosen]
            taken = min(count, len(pool))
            if taken:
                chosen.extend(rng.choice(pool, size=taken, replace=False).tolist())
            # Small/overlapping pools are filled uniformly without duplicates.
            self._fill(chosen, len(chosen) + count - taken, rng)
        self._fill(chosen, len(chosen) + cfg["random_negatives"], rng)
        return chosen

    def _fill(self, chosen, size, rng):
        if size > len(self.catalog):
            raise ValueError("Negative count exceeds distinct catalog products")
        while len(chosen) < size:
            candidate = int(rng.integers(len(self.catalog)))
            if candidate not in chosen:
                chosen.append(candidate)


class TokenStore:
    """CPU token IDs only; dynamic padding and length-sorted evaluation batches."""

    def __init__(self, tokenizer, data, encoder_config, batch_size=1024):
        self.tokenizer = tokenizer
        self.products = self.tokenize(
            [product_text(row, encoder_config.product_fields) for row in data.catalog],
            encoder_config.passage_prefix, encoder_config.max_length, batch_size)
        self.reviews = self.tokenize(
            [review["text"] for row in data.queries for review in row["reviews"]],
            encoder_config.query_prefix, encoder_config.max_length, batch_size)

    def tokenize(self, texts, prefix, max_length, batch_size):
        result = []
        for start in range(0, len(texts), batch_size):
            tokens = self.tokenizer([prefix + t for t in texts[start:start + batch_size]],
                                    truncation=True, max_length=max_length, padding=False)
            result.extend({key: value[i] for key, value in tokens.items()}
                          for i in range(len(tokens["input_ids"])))
        return result

    def pad(self, records, device, multiple=8):
        batch = self.tokenizer.pad(records, padding=True, pad_to_multiple_of=multiple, return_tensors="pt")
        return {key: value.to(device) for key, value in batch.items()}

    def training_batch(self, data, queries, epoch):
        candidates = np.asarray([data.sample(int(q), epoch) for q in queries], dtype=np.int64)
        # Encode repeated candidate products once per microbatch; gradients scatter back.
        unique, inverse = np.unique(candidates, return_inverse=True)
        reviews = [self.reviews[int(q) * 5 + j] for q in queries for j in range(5)]
        products = [self.products[int(i)] for i in unique]
        labels = data.categories[[data.train_position[int(q)] for q in queries]]
        return reviews, products, inverse.reshape(candidates.shape), labels
