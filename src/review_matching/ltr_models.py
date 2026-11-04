"""Frozen-encoder ranking heads and explicit query-level ranking losses."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ltr_data import FEATURE_NAMES


def fit_standardizer(cache, queries):
    # Statistics use training pairs only; constant features are divided by 1.
    total = np.zeros(len(FEATURE_NAMES), np.float64)
    square = total.copy()
    count = 0
    for q in queries:
        a, b = cache.offsets[q:q + 2]
        block = np.asarray(cache.features[a:b], np.float64)
        total += block.sum(0)
        square += (block * block).sum(0)
        count += len(block)
    if count == 0:
        raise ValueError("Empty standardizer training set")
    mean = total / count
    variance = np.maximum(square / count - mean * mean, 0)
    scale = np.sqrt(variance)
    scale[scale == 0] = 1
    return mean.astype(np.float32), scale.astype(np.float32)


class RankingHead(nn.Module):
    def __init__(self, feature_count, embedding_dim, config, mean=None, scale=None):
        super().__init__()
        self.config = config
        self.register_buffer("mean", torch.zeros(feature_count) if mean is None else torch.tensor(mean))
        self.register_buffer("scale", torch.ones(feature_count) if scale is None else torch.tensor(scale))
        self.projection = (nn.Linear(embedding_dim, config["projection_dim"], bias=False)
                           if config["head"] == "interaction" else None)
        width = feature_count + (5 if self.projection is not None else 0)
        layers = []
        for hidden in config["hidden_dims"]:
            layers.extend((nn.Linear(width, hidden), nn.GELU(), nn.Dropout(config["dropout"])))
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.scorer = nn.Sequential(*layers)
        # Start exactly at the configured dense score, then learn a residual.
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, features, reviews=None, unique_products=None, product_inverse=None):
        """[B,K,F], [B,5,D], [U,D], [B,K] -> [B,K] logits.

        Project each distinct candidate product once per minibatch. Shared W
        learns cosine in a new metric space; sorting over five reviews
        makes the scorer invariant to their order. No backbone is loaded.
        """
        inputs = (features - self.mean) / self.scale
        if self.projection is not None:
            q = self.projection(reviews)                 # [B,5,H]
            p = self.projection(unique_products)[product_inverse]  # [B,K,H]
            # Explicit angular metric learning, performed in float32. No epsilon
            # is introduced: a collapsed zero projection is an experiment error.
            q, p = q.float(), p.float()
            qnorm, pnorm = q.norm(dim=-1, keepdim=True), p.norm(dim=-1, keepdim=True)
            if (qnorm == 0).any() or (pnorm == 0).any():
                raise FloatingPointError("Zero vector in learned cosine projection")
            interaction = torch.bmm(q / qnorm, (p / pnorm).transpose(1, 2))
            ordered = interaction.sort(dim=1, descending=True).values.transpose(1, 2)
            inputs = torch.cat((inputs, ordered), dim=-1)
        residual = self.scorer(inputs).squeeze(-1).float()
        return residual + features[..., FEATURE_NAMES.index("dense_top2")] * self.config["residual_scale"]


def ranking_loss(scores, targets, mask, objective, cutoff=10, temperature=1.):
    """Every training query has exactly one positive. Padding has no gradient."""
    if (scores.ndim != 2 or mask.shape != scores.shape or targets.shape != (len(scores),)
            or (targets < 0).any() or (targets >= scores.shape[1]).any()
            or not mask.gather(1, targets[:, None]).all()):
        raise ValueError("Invalid query-group ranking loss inputs")
    logits = (scores.float() / temperature).masked_fill(~mask, -torch.inf)
    if objective == "listwise":
        return F.cross_entropy(logits, targets)
    if objective != "lambda_ndcg":
        raise ValueError("Unknown ranking objective")
    # Binary relevance: IDCG@k=1. Rank computation is deliberately detached;
    # the logistic pair term still differentiates both positive and negative.
    with torch.no_grad():
        order = torch.argsort(logits, dim=1, descending=True, stable=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(1, scores.shape[1] + 1, device=scores.device).expand_as(order))
        discount = torch.where(ranks <= cutoff, 1. / torch.log2(ranks.float() + 1), 0.)
        weights = (discount - discount.gather(1, targets[:, None])).abs() * mask
        weights.scatter_(1, targets[:, None], 0.)
        normalizer = weights.sum(1)
        normalizer = torch.where(normalizer > 0, normalizer, 1.)
    positive = scores.float().gather(1, targets[:, None])
    # Do not multiply infinity by zero for padded candidates.
    pairs = F.softplus((scores.float() - positive) / temperature) * weights
    return (pairs.sum(1) / normalizer).mean()


def sample_pair_indices(cache, queries, negatives, hard_fraction, rng):
    """Return padded pair rows, valid mask, and local positive positions.

    negatives=None uses the complete union. Mixed sampling includes the true
    positive only when already retrieved, then fixed RRF-hard and random pool
    negatives. Candidate misses are never injected into the cache.
    """
    selected, targets = [], []
    rrf_column = FEATURE_NAMES.index("rrf")
    for q in queries:
        a, b = cache.offsets[q:q + 2]
        local = np.arange(b - a)
        positive = cache.targets[q]
        if negatives is not None and positive >= 0 and len(local) > negatives + 1:
            others = local[local != positive]
            order = np.lexsort((cache.candidates[a:b][others], -cache.features[a:b, rrf_column][others]))
            hard_count = min(round(negatives * hard_fraction), len(others))
            hard = others[order[:hard_count]]
            rest = np.setdiff1d(others, hard)
            random = rng.choice(rest, negatives - hard_count, replace=False)
            local = np.sort(np.concatenate(([positive], hard, random)))
        targets.append(int(np.flatnonzero(local == positive)[0]) if positive >= 0 else -1)
        selected.append(local + a)
    width = max(map(len, selected))
    pair_rows = np.zeros((len(queries), width), np.int64)
    mask = np.zeros_like(pair_rows, bool)
    for i, selected_rows in enumerate(selected):
        pair_rows[i, :len(selected_rows)] = selected_rows
        mask[i, :len(selected_rows)] = True
    return pair_rows, mask, np.asarray(targets, np.int64)


class BatchStore:
    def __init__(self, cache, device, residency, memory_fraction, interaction):
        self.cache, self.device, self.interaction = cache, torch.device(device), interaction
        self.features = None
        required = cache.features.nbytes + cache.candidates.nbytes
        if interaction:
            required += cache.products.nbytes + cache.reviews.nbytes
        if residency not in ("auto", "cpu", "gpu"):
            raise ValueError("Unknown data residency")
        use_gpu = self.device.type == "cuda" and residency != "cpu"
        if use_gpu and residency == "auto":
            use_gpu = required < torch.cuda.mem_get_info(self.device)[0] * memory_fraction
        self.residency = "gpu" if use_gpu else "cpu"
        if use_gpu:
            self.features = torch.tensor(np.asarray(cache.features), device=device)
        self.products = self.reviews = None
        if interaction:
            # Even for CPU feature streaming, embeddings are copied only once.
            location = device if use_gpu else "cpu"
            self.products = torch.tensor(np.asarray(cache.products), device=location)
            self.reviews = torch.tensor(np.asarray(cache.reviews), device=location)

    def batch(self, queries, negatives=None, hard_fraction=0., rng=None):
        rng = np.random.default_rng(0) if rng is None else rng
        rows, mask, targets = sample_pair_indices(self.cache, queries, negatives, hard_fraction, rng)
        if self.features is None:
            features = self.transfer(torch.from_numpy(self.cache.features[rows]))
        else:
            features = self.features[torch.as_tensor(rows, device=self.device)]
        kwargs = {"features": features}
        if self.interaction:
            candidates = self.cache.candidates[rows]
            unique, inverse = np.unique(candidates, return_inverse=True)
            source_device = self.products.device
            kwargs.update(reviews=self.transfer(self.reviews[torch.as_tensor(queries, device=source_device)]),
                          unique_products=self.transfer(self.products[torch.as_tensor(unique, device=source_device)]),
                          product_inverse=torch.as_tensor(inverse.reshape(rows.shape), device=self.device))
        return kwargs, torch.as_tensor(targets, device=self.device), torch.as_tensor(mask, device=self.device)

    def transfer(self, tensor):
        if tensor.device == self.device:
            return tensor
        if self.device.type == "cuda" and tensor.device.type == "cpu":
            return tensor.pin_memory().to(self.device, non_blocking=True)
        return tensor.to(self.device)
