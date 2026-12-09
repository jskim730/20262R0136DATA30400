"""Exact gold ranks and Recall/MRR metrics."""

import numpy as np

from .bm25 import deterministic_top_k


RECALL_CUTOFFS = (1, 5, 10, 100, 500, 1000)


def exact_gold_ranks(scores, gold):
    """[B,C] or [B,5,C] -> exact 1-based ranks, including catalog-order ties."""
    gold = np.asarray(gold, dtype=np.int64)
    if scores.ndim not in (2, 3) or len(scores) != len(gold) or not np.isfinite(scores).all():
        raise ValueError("Invalid score/gold shape or non-finite scores")
    if np.any(gold < 0) or np.any(gold >= scores.shape[-1]):
        raise ValueError("Gold position outside catalog")
    view = (len(gold),) + (1,) * (scores.ndim - 1)
    truth = np.take_along_axis(scores, gold.reshape(view), axis=-1)
    earlier = np.arange(scores.shape[-1]) < gold.reshape(view)
    return (1 + (scores > truth).sum(axis=-1)
            + ((scores == truth) & earlier).sum(axis=-1)).astype(np.int32)


def rank_batch(scores, gold, top_k):
    indices = np.empty((len(scores), top_k), dtype=np.int32)
    values = np.empty((len(scores), top_k), dtype=np.float32)
    for i, row in enumerate(scores):
        indices[i] = deterministic_top_k(row, top_k)
        values[i] = row[indices[i]]
    return indices, values, exact_gold_ranks(scores, gold)


def rank_metrics(ranks, max_cutoff=1000):
    ranks = np.asarray(ranks)
    if ranks.ndim != 1 or not len(ranks) or np.any(ranks < 1):
        raise ValueError("Expected positive 1-based ranks")
    return {"queries": len(ranks),
            **{f"recall@{k}": float((ranks <= k).mean()) for k in RECALL_CUTOFFS if k <= max_cutoff},
            "mrr@10": float(np.where(ranks <= 10, 1. / ranks, 0).mean()),
            "hits@10": int((ranks <= 10).sum())}


def gold_ranks(rows, gold):
    miss = np.iinfo(np.int32).max
    return np.array([next((rank for rank, item in enumerate(items, 1) if item == target), miss)
                     for items, target in zip(rows, gold, strict=True)], dtype=np.int32)
