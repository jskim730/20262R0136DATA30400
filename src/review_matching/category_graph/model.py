"""Frozen-E5 category probabilities and relation-aware residual ranking."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..dense import rank_metrics
from ..ltr_training import atomic_checkpoint, seed_runtime


@torch.inference_mode()
def category_probabilities(head, tree, reviews, batch_size):
    probabilities = [[] for _ in tree.levels]
    for batch in reviews.split(batch_size):
        hidden = head.trunk(batch.mean(1))
        parent = torch.ones((len(batch), 1), dtype=torch.float32)
        for depth, layer in enumerate(head.outputs):
            logits = layer(hidden)
            current = torch.empty_like(logits)
            # Each child belongs to exactly one parent. Marginalize all paths.
            for index, children in enumerate(tree.masks[depth]):
                current[:, children] = parent[:, index:index + 1] * logits[:, children].softmax(1)
            torch.testing.assert_close(current.sum(1), torch.ones(len(batch)), rtol=1e-5, atol=1e-5)
            probabilities[depth].append(current)
            parent = current
    return [torch.cat(blocks) for blocks in probabilities]


@torch.inference_mode()
def product_messages(products, anchor_ids, anchor_labels, tree, neighbors, batch_size):
    """Soft paths and relation means from train-labeled catalog anchors."""
    anchors = products[anchor_ids]
    self_positions = torch.full((len(products),), -1, dtype=torch.long)
    self_positions[anchor_ids] = torch.arange(len(anchor_ids))
    # Each path representation receives a message from every prefix ancestor.
    leaf_paths = tree.labels(tree.paths)
    leaf_features = torch.zeros((len(tree.paths), products.shape[1]), dtype=products.dtype)
    for depth, level in enumerate(tree.levels):
        classes = anchor_labels[:, depth]
        centroids = torch.zeros((len(level), products.shape[1]), dtype=products.dtype)
        centroids.index_add_(0, classes, anchors)
        leaf_features += F.normalize(centroids, dim=1)[leaf_paths[:, depth]] / len(tree.levels)
    item_messages = torch.empty_like(products)
    path_messages = torch.empty_like(products)
    neighbor_labels = torch.empty((len(products), neighbors, len(tree.levels)), dtype=torch.long)
    neighbor_ids = torch.empty((len(products), neighbors), dtype=torch.int32)
    for start in range(0, len(products), batch_size):
        stop = min(start + batch_size, len(products))
        similarity = products[start:stop] @ anchors.T
        self_columns = self_positions[start:stop]
        has_self = self_columns >= 0
        similarity[has_self, self_columns[has_self]] = -torch.inf
        indices = similarity.topk(neighbors, dim=1).indices
        labels = anchor_labels[indices]
        neighbor_labels[start:stop] = labels
        neighbor_ids[start:stop] = anchor_ids[indices].to(torch.int32)
        item_messages[start:stop] = F.normalize(anchors[indices].mean(1), dim=1)
        path_messages[start:stop] = F.normalize(leaf_features[labels[..., -1]].mean(1), dim=1)
    return neighbor_ids, neighbor_labels, item_messages, path_messages


def category_matches(probabilities, neighbor_labels, candidates, batch_size):
    """Mean over votes is the dot product of query and product distributions."""
    values = torch.empty((*candidates.shape, len(probabilities)), dtype=torch.float32)
    for start in range(0, len(candidates), batch_size):
        stop = min(start + batch_size, len(candidates))
        labels = neighbor_labels[candidates[start:stop]]
        row = torch.arange(stop - start)[:, None, None]
        for depth, query_probs in enumerate(probabilities):
            values[start:stop, :, depth] = query_probs[start:stop][row, labels[..., depth]].mean(-1)
    return values


def candidate_ranks(scores, candidates, targets):
    """Ranks within the fixed pool; all retrieval misses get a sentinel."""
    gold_positions = targets.clamp_min(0)[:, None]
    truth = scores.gather(1, gold_positions)
    gold_ids = candidates.gather(1, gold_positions)
    higher = (scores > truth) | ((scores == truth) & (candidates < gold_ids))
    ranks = 1 + higher.sum(1)
    return torch.where(targets >= 0, ranks, candidates.shape[1] + 1).numpy()


class CategoryGraphRanker(nn.Module):
    """Mean aggregation with a separate learned projection per relation."""

    def __init__(self, dimensions, hidden, relations):
        super().__init__()
        self.projection = nn.Linear(dimensions, hidden, bias=False)
        self.scorer = nn.Sequential(nn.Linear(10, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)
        self.relations = nn.ModuleList(nn.Linear(dimensions, hidden, bias=False) for _ in range(relations))

    def product_vectors(self, inputs):
        vectors = self.projection(inputs[0])
        # Linear transforms commute with fixed, weighted mean aggregation.
        for layer, messages in zip(self.relations, inputs[1:], strict=True):
            vectors = vectors + layer(messages)
        return F.normalize(vectors, dim=-1)

    def forward(self, reviews, products, matches, baseline):
        query = F.normalize(self.projection(reviews), dim=-1)
        similarities = (query @ products.transpose(1, 2)).sort(dim=1, descending=True).values.transpose(1, 2)
        features = torch.cat((similarities, matches, baseline.float().unsqueeze(-1)), dim=-1)
        return self.scorer(features).squeeze(-1)


@torch.inference_mode()
def predict(model, features, data, queries, batch_size, temperature):
    model.eval()
    projected = model.product_vectors(features)
    ranks = []
    for rows in queries.split(batch_size):
        candidates = data["candidates"][rows]
        scores = rerank_scores(model, projected, data, rows, temperature)
        ranks.append(candidate_ranks(scores, candidates, data["targets"][rows]))
    return np.concatenate(ranks)


def rerank_scores(model, projected, data, rows, temperature):
    candidates = data["candidates"][rows]
    baseline = data["prior"][rows]
    delta = model(data["reviews"][rows], projected[candidates], data["matches"][rows], baseline)
    scores = baseline + temperature * delta.double()
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite evaluation scores")
    return scores


@torch.no_grad()
def boundary_columns(model, features, candidates, reviews, matches, baseline, targets, temperature, cutoff):
    """Find the cutoff-th highest negative under the current full-pool logits."""
    ids, inverse = torch.unique(candidates, return_inverse=True)
    products = model.product_vectors([feature[ids] for feature in features])[inverse]
    scores = baseline.float() / temperature + model(reviews, products, matches, baseline)
    scores.scatter_(1, targets[:, None], -torch.inf)
    return scores.argsort(dim=1, descending=True, stable=True)[:, cutoff - 1:cutoff]


def fit_ranker(name, features, data, split, settings, seed, output):
    seed_runtime(seed, settings["threads"])
    model = CategoryGraphRanker(features[0].shape[-1], settings["hidden"], len(features) - 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    batch_size = settings["batch_size"]
    temperature = settings["temperature"]
    train = split["train"][data["targets"][split["train"]] >= 0]
    if not len(train):
        raise ValueError("No training queries with positives in their candidate pools")
    boundary_weight = settings.get("boundary_weight", 0.)
    cutoff = settings.get("boundary_cutoff", 10)
    if not 1 <= cutoff < data["candidates"].shape[1] or not np.isfinite(boundary_weight) or boundary_weight < 0:
        raise ValueError("Invalid boundary loss settings")
    has_validation = "valid" in split
    rng = np.random.default_rng(seed)
    best_key = (-1, -1.)
    checkpoint = output / f"{name}.pt"
    history = []
    gradient_checked = False
    for epoch in range(0 if has_validation else 1, settings["epochs"] + 1):
        model.train()
        losses = []
        boundary_losses = []
        if epoch:
            order = torch.from_numpy(rng.permutation(train.numpy()))
            for rows in order.split(batch_size):
                candidates = data["candidates"][rows]
                targets = data["targets"][rows]
                priority = rng.random(candidates.shape)
                priority[:, :settings["hard_negatives"]] += 2
                priority[np.arange(len(rows)), targets] = 4
                chosen = np.argpartition(-priority, settings["train_candidates"] - 1, axis=1)[:, :settings["train_candidates"]].copy()
                columns = torch.from_numpy(chosen)
                positive = (columns == targets[:, None]).long().argmax(1)
                batch_prior = data["prior"][rows]
                batch_matches = data["matches"][rows]
                batch_reviews = data["reviews"][rows]
                if boundary_weight:
                    cutoff_column = boundary_columns(model, features, candidates, batch_reviews, batch_matches,
                                                     batch_prior, targets, temperature, cutoff)
                    columns = torch.cat((columns, cutoff_column), dim=1)
                ids = candidates.gather(1, columns)
                baseline = batch_prior.gather(1, columns)
                matches = batch_matches.gather(1, columns[..., None].expand(-1, -1, 4))
                products = model.product_vectors([feature[ids] for feature in features])
                logits = baseline.float() / temperature + model(batch_reviews, products, matches, baseline)
                if boundary_weight:
                    positive_score = logits.gather(1, positive[:, None]).squeeze(1)
                    boundary = F.softplus(logits[:, -1] - positive_score).mean()
                    loss = F.cross_entropy(logits[:, :-1], positive) + boundary_weight * boundary
                    boundary_losses.append(boundary.item())
                else:
                    loss = F.cross_entropy(logits, positive)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite ranking loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not gradient_checked and len(losses) == 1:
                    weights = [model.projection.weight, *(layer.weight for layer in model.relations)]
                    if not all(w.grad is not None and torch.isfinite(w.grad).all() and w.grad.norm() > 0 for w in weights):
                        raise FloatingPointError("Invalid self or relation projection gradient")
                    gradient_checked = True
                optimizer.step()
                losses.append(loss.item())
        metrics = None
        if has_validation:
            valid = predict(model, features, data, split["valid"], batch_size, temperature)
            metrics = rank_metrics(valid, max_cutoff=10)
            key = (metrics["hits@10"], metrics["mrr@10"])
            if key > best_key:
                best_key = key
                atomic_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                               "epoch": epoch, "valid": metrics})
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else None, "valid": metrics}
        if boundary_losses:
            record["boundary_loss"] = float(np.mean(boundary_losses))
        history.append(record)
        print(name, record, flush=True)
    if not has_validation:
        atomic_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "epoch": settings["epochs"], "valid": None})
        return None, None, {"epochs": settings["epochs"], "gradient_verified": gradient_checked,
                            "train_queries_with_positive": len(train), "history": history}
    best = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(best["model"])
    valid = predict(model, features, data, split["valid"], batch_size, temperature)
    if rank_metrics(valid, max_cutoff=10) != best["valid"]:
        raise ValueError("Checkpoint replay differs from selected validation metrics")
    test = predict(model, features, data, split["test"], batch_size, temperature)
    return valid, test, {"best_epoch": best["epoch"], "gradient_verified": gradient_checked,
                         "train_queries_with_positive": len(train), "history": history}
