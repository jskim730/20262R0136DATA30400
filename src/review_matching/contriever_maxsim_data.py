"""Verified inputs, token batches and deterministic curriculum sampling."""

import hashlib
import json

import numpy as np
import torch

from .category_hierarchy import PathTaxonomy, stratified_split
from .dense_experiment import check_hashes, read_json, resolve
from .encoder_data import product_text, query_texts
from .processed_data import ProcessedSource


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class ExperimentData:
    def __init__(self, config, smoke=False):
        source = ProcessedSource(config["data_dir"], config["data_manifest_sha256"])
        catalog, catalog_hash = source("catalog")
        queries, query_hash = source("train_gold")
        catalog_ids = [row["item_id"] for row in catalog]
        query_ids = [row["query_id"] for row in queries]
        positions = {item: i for i, item in enumerate(catalog_ids)}
        gold = np.asarray([positions[row["item_id"]] for row in queries], dtype=np.int64)
        if len(np.unique(gold)) != len(queries):
            raise ValueError("Stratification requires unique gold products")
        paths = [row["category_path"] for row in queries]
        self.taxonomy = PathTaxonomy([path.split(" > ") for path in paths])
        self.labels = self.taxonomy.leaf_ids(paths)
        self.split = stratified_split(self.labels, config["validation_count"], config["seed"])
        if fingerprint(self.split) != config["split_sha256"]:
            raise ValueError("Split does not match the pinned stratified split")
        self.train = np.asarray(self.split["train"], dtype=np.int64)
        self.valid = np.asarray(self.split["valid"], dtype=np.int64)

        folder = resolve(config["bm25_run"])
        summary = read_json(folder / "summary.json")
        files = ("catalog_ids.json", "train_gold/query_ids.json", "train_gold/top_indices.npy")
        hashes = {name: summary["artifact_sha256"][name] for name in files}
        check_hashes(folder, hashes)
        if (summary["status"] != "complete" or summary["catalog_source_sha256"] != catalog_hash
                or summary["datasets"]["train_gold"]["source_sha256"] != query_hash
                or read_json(folder / files[0]) != catalog_ids or read_json(folder / files[1]) != query_ids):
            raise ValueError("BM25 input provenance or row order differs")
        bm25 = np.load(folder / files[2], allow_pickle=False)
        depth = config["mining"]["source_depth"]
        if (bm25.ndim != 2 or len(bm25) != len(queries) or bm25.shape[1] < depth
                or bm25.dtype.kind not in "iu" or np.any((bm25 < 0) | (bm25 >= len(catalog)))
                or np.any(np.diff(np.sort(bm25, axis=1), axis=1) == 0)):
            raise ValueError("Invalid BM25 candidate matrix")

        # Smoke keeps real BM25 rows, all same-path options for its train rows,
        # and a closed catalog for a fast end-to-end evaluation.
        keep = np.arange(len(catalog))
        held_out = gold[self.valid]
        self.label_by_product = np.full(len(catalog), -1, dtype=np.int64)
        self.label_by_product[gold[self.train]] = self.labels[self.train]
        if smoke:
            sizes = config["smoke"]
            self.train = self.train[:sizes["train_queries"]]
            self.valid = self.valid[:sizes["validation_queries"]]
            keep = np.unique(np.concatenate((
                np.arange(min(len(catalog), sizes["catalog_prefix"])), gold[self.valid], gold[self.train],
                bm25[self.train, :depth].ravel(),
                np.flatnonzero(np.isin(self.label_by_product, self.labels[self.train])),
            )))
        lookup = np.full(len(catalog), -1, dtype=np.int64)
        lookup[keep] = np.arange(len(keep))
        self.gold = lookup[gold]
        self.catalog_ids = [catalog_ids[i] for i in keep]
        self.query_ids = query_ids
        self.catalog = [catalog[i] for i in keep]
        self.queries = queries
        self.bm25 = lookup[bm25[self.train, :depth]]
        self.allowed = ~np.isin(keep, held_out)
        self.random = np.flatnonzero(self.allowed)
        self.label_by_product = self.label_by_product[keep]
        self.same_path = [np.flatnonzero(self.label_by_product == label)
                          for label in range(self.taxonomy.sizes[-1])]
        self.identity = {"catalog_sha256": catalog_hash, "queries_sha256": query_hash,
                         "split_sha256": fingerprint(self.split), "bm25_sha256": hashes}

    def eligible(self, products, query):
        return products[(products >= 0) & (products != self.gold[query]) & self.allowed[products]]


def tokenize(tokenizer, texts, limit):
    rows = []
    fallbacks = 0
    for start in range(0, len(texts), 512):
        result = tokenizer(texts[start:start + 512], truncation=True, max_length=limit,
                           return_attention_mask=False, return_token_type_ids=False,
                           return_special_tokens_mask=True)
        for ids, special in zip(result["input_ids"], result["special_tokens_mask"]):
            if all(special):
                rows.append(([tokenizer.cls_token_id, tokenizer.unk_token_id, tokenizer.sep_token_id],
                             [1, 0, 1]))
                fallbacks += 1
            else:
                rows.append((ids, special))
    return rows, fallbacks


class Tokens:
    def __init__(self, tokenizer, data, config, *, selected=None):
        self.pad_id = tokenizer.pad_token_id
        if selected is None:
            selected = np.union1d(data.train, data.valid)
        self.query_index = {row: i for i, row in enumerate(selected)}
        reviews = query_texts([data.queries[i] for i in selected], "per_review")
        products = [product_text(row, config["product_fields"]) or "-" for row in data.catalog]
        self.reviews, self.fallback_reviews = tokenize(tokenizer, reviews, config["query_length"])
        self.products, self.fallback_products = tokenize(tokenizer, products, config["doc_length"])

    def review_rows(self, queries):
        return np.asarray([self.query_index[i] for i in queries])[:, None] * 5 + np.arange(5)

    def batch(self, rows, device):
        width = max(len(ids) for ids, _ in rows)
        ids = np.full((len(rows), width), self.pad_id, dtype=np.int64)
        attention = np.zeros(ids.shape, dtype=bool)
        content = np.zeros_like(attention)
        for i, (sequence, special) in enumerate(rows):
            ids[i, :len(sequence)] = sequence
            attention[i, :len(sequence)] = True
            content[i, :len(sequence)] = np.logical_not(special)
        return tuple(torch.from_numpy(array).to(device) for array in (ids, attention, content))


def sample_candidates(data, train_row, epoch, stage, config, dense=None, global_pool=None, same_pool=None):
    query = int(data.train[train_row])
    rng = np.random.default_rng([config["seed"], epoch, query])
    selected = [int(data.gold[query])]
    left, right = stage["bm25_ranks"]
    bm25 = data.bm25[train_row]
    if stage["same"]:
        same = same_pool[train_row]
        ranked = global_pool[train_row]
    else:
        same = np.empty(0, dtype=np.int32)
        lo, hi = config["mining"]["dense_ranks"]
        ranked = dense[train_row, lo - 1:hi] if stage["dense"] else same
    choices = (
        ("same", same[:config["mining"]["same_depth"]], same),
        ("dense", ranked[:config["mining"]["global_depth"]] if stage["same"] else ranked,
         ranked if stage["same"] or not stage["dense"] else dense[train_row]),
        ("bm25", bm25[left - 1:right], bm25),
    )
    fallbacks = 0
    for key, primary, backup in choices:
        count = stage[key]
        if count == 0:
            continue
        pool = data.eligible(primary, query)
        pool = pool[~np.isin(pool, selected)]
        selected.extend(rng.choice(pool, min(count, len(pool)), replace=False).tolist())
        missing = max(count - len(pool), 0)
        if missing:
            reserve = data.eligible(backup, query)
            reserve = reserve[~np.isin(reserve, selected)]
            if len(reserve) < missing:
                raise ValueError(f"Insufficient {key} negatives for train row {train_row}")
            selected.extend(reserve[:missing].tolist())
            fallbacks += missing
    # Uniform sampling with rejection uses constant memory for the catalog pool.
    target = len(selected) + stage["random"]
    while len(selected) < target:
        candidate = int(rng.choice(data.random))
        if candidate not in selected:
            selected.append(candidate)
    return selected, fallbacks
