"""Fixed-budget RRF with the additional Contriever Stage 2 checkpoint."""

from types import SimpleNamespace

import numpy as np
import torch

from ..common.io import atomic_npz, file_sha256, read_json, resolve, save_json
from .stage2_training import initial_weights, model_contract


SOURCES = ("epoch5", "bm25", "stage2")


def load_policy(path):
    policy = read_json(resolve(path))
    if (set(policy["weights"]) != set(SOURCES)
            or any(not np.isfinite(w) or w <= 0 for w in policy["weights"].values())
            or not np.isclose(sum(policy["weights"].values()), 1.0)
            or not np.isfinite(policy["constant"]) or policy["constant"] <= 0):
        raise ValueError("Invalid Stage 2 RRF weights or constant")
    return policy


def stage2_weights(retrieval, policy):
    path = resolve(retrieval.kaggle["assets"]) / retrieval.kaggle["stage2_member"]
    return initial_weights(path, model_contract(retrieval.stage1, retrieval.expected),
                           policy["stage2_sha256"])


def stage2_order(sources, policy):
    """Original RRF order over the complete union for one query."""
    items = np.unique(np.concatenate(sources))
    scores = np.zeros(len(items))
    for name, rows in zip(SOURCES, sources, strict=True):
        scores[np.searchsorted(items, rows)] += policy["weights"][name] / (
            policy["constant"] + np.arange(1, len(rows) + 1))
    return items[np.lexsort((items, -scores))]


def stage2_candidates(epoch5, lexical, stage2, depth, policy):
    sources = (epoch5, lexical, stage2)
    if (any(source.ndim != 2 or len(source) != len(epoch5) for source in sources)
            or not 0 < depth <= epoch5.shape[1]):
        raise ValueError("Stage 2 RRF requires aligned rankings and enough candidates")
    ranked = np.empty((len(epoch5), depth), dtype=np.int32)
    for index, lists in enumerate(zip(*sources, strict=True)):
        ranked[index] = stage2_order(lists, policy)[:depth]
    return ranked


def save_stage1_dev_candidates(output, retrieval, depth):
    """Stage 1 RRF (epoch 5 + BM25) development candidates used by the ModernBERT overlap probe and D_new."""
    rows, _, _, provenance = retrieval.development(depth)
    path = output / "rrf_rows.npz"
    atomic_npz(path, query_rows=retrieval.valid, rows=rows)
    save_json(output / "summary.json", {
        "schema": 1, "retrieval": retrieval.identity, "source": provenance, "depth": depth, "queries": len(rows),
        "gold_in_candidates": int((rows == retrieval.gold[retrieval.valid, None]).any(axis=1).sum()),
        "artifact_sha256": {path.name: file_sha256(path)},
    })


def save_five_review_candidates(output, retrieval, depth, policy):
    _, lexical, sources, provenance = retrieval.development(depth)
    if provenance["stage2"] != policy["stage2_sha256"]:
        raise ValueError("Archived five-review ranks use a different Stage 2 checkpoint")
    rows = stage2_candidates(sources[0][0], lexical, sources[2][0], depth, policy)
    path = output / "rrf_rows.npz"
    atomic_npz(path, query_rows=retrieval.valid, rows=rows)
    save_json(output / "summary.json", {
        "schema": 1, "retrieval": retrieval.identity, "source": provenance, "stage2_rrf": policy,
        "queries": len(rows), "depth": depth,
        "gold_in_candidates": int((rows == retrieval.gold[retrieval.valid, None]).any(axis=1).sum()),
        "artifact_sha256": {path.name: file_sha256(path)},
    })


def save_test_candidates(output, retrieval, depth, policy, source_run):
    # A source run is required so this CPU step can only read complete search caches.
    args = SimpleNamespace(test_source_run=source_run)
    _, lexical, sources, source = retrieval.test_sources(
        args, torch.device("cpu"), output, depth, policy["stage2_sha256"])
    rows = stage2_candidates(sources[0][0], lexical, sources[2][0], depth, policy)
    path = output / "test_candidates.npz"
    atomic_npz(path, rows=rows, query_ids=np.asarray(retrieval.data.query_ids),
               catalog_ids=np.asarray(retrieval.data.catalog_ids))
    attachable = np.isin(rows, retrieval.gold).sum().item()
    save_json(output / "summary.json", {
        "schema": 1, "status": "complete", "retrieval": retrieval.identity,
        "stage2_rrf": policy, "source": source, "queries": len(rows), "depth": depth,
        "attachable": attachable, "pairs": rows.size + 2 * attachable,
        "artifact_sha256": {path.name: file_sha256(path)},
    })
