"""Exact frozen-vector retrieval. All scores are CPU float32; no ANN or fitting."""

import numpy as np
import torch

from .bm25 import deterministic_top_k


METHODS = ("mean", "max", "top2", "medoid")
RECALL_CUTOFFS = (1, 5, 10, 100, 500, 1000)


def validate_vectors(vectors, shape, atol=1e-5):
    if vectors.shape != tuple(shape) or vectors.dtype != np.float32:
        raise ValueError("Unexpected embedding shape or dtype")
    for start in range(0, len(vectors), 1024):
        block = vectors[start:start + 1024]
        if not np.isfinite(block).all():
            raise ValueError("Non-finite embeddings")
        if not np.allclose(np.linalg.norm(block, axis=-1), 1., rtol=0, atol=atol):
            raise ValueError("Expected unit embeddings; inputs are never silently renormalized")


def medoid_indices(reviews):
    """[B,5,D] -> [B]; maximize mean cosine to the OTHER four reviews.

    Excluding the diagonal avoids a numerical self-similarity tie breaker.
    argmax resolves exact ties by original review order. Labels are not inputs.
    """
    if reviews.ndim != 3 or reviews.shape[1] != 5:
        raise ValueError("Expected [B,5,D] reviews")
    similarity = reviews @ reviews.transpose(1, 2)
    similarity.diagonal(dim1=1, dim2=2).zero_()
    return (similarity.sum(dim=2) / 4).argmax(dim=1)


def score_batch(products, reviews, queries):
    """[C,D], [B,5,D], [B,D] -> four [B,C] scores and [B,5,C].

    Products and queries are already unit vectors. The cached mean query is
    used directly, preserving its original normalization. Top-2 selection is
    per candidate product, whereas the medoid is chosen once per query.
    """
    if (products.ndim != 2 or reviews.ndim != 3 or reviews.shape[1] != 5
            or queries.shape != (reviews.shape[0], products.shape[1])
            or reviews.shape[2] != products.shape[1]):
        raise ValueError("Incompatible dense retrieval shapes")
    if any(x.dtype != torch.float32 or x.device.type != "cpu" for x in (products, reviews, queries)):
        raise ValueError("This exact reference path requires CPU float32 tensors")
    selected = medoid_indices(reviews)
    # One shared multiplication for the mean query and the five review vectors.
    inputs = torch.cat((queries[:, None, :], reviews), dim=1)
    scores = (inputs.reshape(-1, products.shape[1]) @ products.T).reshape(len(reviews), 6, -1)
    individual = scores[:, 1:]
    first = individual.max(dim=1).values
    # Remove only ONE winning review, so tied maxima remain valid top-2 values.
    rest = individual.clone()
    winner = individual.argmax(dim=1, keepdim=True)
    rest.scatter_(1, winner, -torch.inf)
    second = rest.max(dim=1).values
    combined = {"mean": scores[:, 0], "max": first, "top2": (first + second) / 2,
                "medoid": individual[torch.arange(len(reviews)), selected]}
    return combined, individual, selected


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


def paired_comparison(ranks, reference, seed, bootstrap_samples):
    hit, base = np.asarray(ranks) <= 10, np.asarray(reference) <= 10
    if hit.shape != base.shape or hit.ndim != 1 or not len(hit):
        raise ValueError("Expected aligned per-query ranks")
    won, lost = int((hit & ~base).sum()), int((~hit & base).sum())
    # This is exactly the paired query bootstrap for a {-1,0,+1} hit delta.
    # Sampling its three counts avoids allocating [replicates,queries] arrays.
    draws = np.random.default_rng(seed).multinomial(
        len(hit), [won / len(hit), lost / len(hit), 1 - (won + lost) / len(hit)],
        size=bootstrap_samples)
    interval = np.quantile((draws[:, 0] - draws[:, 1]) / len(hit), [.025, .975])
    return {"new_hits": won, "new_misses": lost, "both_hit": int((hit & base).sum()),
            "both_miss": int((~hit & ~base).sum()), "delta_recall@10": (won - lost) / len(hit),
            "paired_bootstrap_95_interval": interval.tolist(), "bootstrap_samples": bootstrap_samples}
