"""Review-metadata evidence for the rescorer (date-free features only).

Reference candidates: a conditional-logit matcher scores how well a query's review metadata
  (helpful votes, rating, verified purchase, length) matches a product's training reviews. It is
  fitted on disjoint 3:2 and 2:3 review splits of the same training product against same-leaf
  products and applied to full 5:5 bags.
Bare candidates: a ridge model predicts each catalog product's review-set profile from its text,
  adjusted by a seller residual; a Student-t density compares it with the query's profile.
"""

from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import lsqr
from scipy.special import logsumexp, softmax

from .overlap_evidence import YEAR_MS
from .test_scores import gather

FEATURE_NAMES = ("helpful_kernel", "rating_predictive", "verified_predictive", "length_kernel")


def metadata(rows, orders):
    """[rows, 5, 5]: year, log helpful votes, rating, verified purchase, log word count per review."""
    raw = np.array([[[r["timestamp"]/YEAR_MS, np.log1p(r["helpful_vote"]), r["rating"],
                      float(r["verified_purchase"]), np.log1p(len(r["text"].split()))]
                     for r in row["reviews"]] for row in rows], dtype=np.float64)
    return raw[np.arange(len(raw))[:, None], orders]


def same_leaf_pairs(rows, paths, rng, negatives):
    groups = defaultdict(list)
    for q in rows:
        groups[paths[q]].append(q)
    result = [rows]
    for _ in range(negatives):
        match = {}
        for group in groups.values():
            order = rng.permutation(group)
            if len(order) < 2:
                raise ValueError("Need another training product from each leaf")
            match.update(zip(order, np.roll(order, 1), strict=True))
        result.append(np.array([match[q] for q in rows]))
    return np.tile(rows, len(result)), np.concatenate(result)


def categorical_priors(meta):
    reviews = meta.reshape(-1, 5)
    return [{v: float(np.mean(reviews[:, field] == v)) for v in values}
            for field, values in ((2, (1, 2, 3, 4, 5)), (3, (0, 1)))]


def features(query, reference, priors, cfg):
    """[pairs, Q, 5] and [pairs, R, 5] -> four date-free match features."""
    gap = np.abs(query[:, :, None, :] - reference[:, None, :, :])

    def kernel(field, width):
        return (logsumexp(-gap[..., field] / width, axis=2) - np.log(reference.shape[1])).mean(1)

    def predictive(field, prior):
        mass = cfg["categorical_prior_mass"]
        return sum((query[..., field] == v).mean(1)
                   * np.log(((reference[..., field] == v).sum(1) + mass * p) / (reference.shape[1] + mass))
                   for v, p in prior.items())

    return np.column_stack((kernel(1, cfg["helpful_bandwidth"]), predictive(2, priors[0]),
                            predictive(3, priors[1]), kernel(4, cfg["length_bandwidth"])))


def fit_matcher(meta, rows, paths, cfg):
    """Same-product disjoint 3:2 / 2:3 pairs opposed by same-leaf products."""
    priors = categorical_priors(meta[rows])
    if any(p <= 0. for prior in priors for p in prior.values()):
        raise ValueError("Training reviews do not cover every categorical value")
    rng = np.random.default_rng(cfg["seed"])
    group_size = 1 + cfg["negative_count"]
    groups = []
    for rotation in range(cfg["train_rotations"]):
        left, right = same_leaf_pairs(rows, paths, rng, cfg["negative_count"])
        ordered = np.roll(meta, rotation, axis=1)
        for query_count in (3, 2):
            values = features(ordered[left, :query_count], ordered[right, query_count:], priors, cfg)
            groups.append(values.reshape(group_size, len(rows), -1).transpose(1, 0, 2))
    x = np.concatenate(groups, axis=0)
    x -= x.mean(1, keepdims=True)

    def objective(weights):
        logits = x @ weights
        probabilities = softmax(logits, axis=1)
        loss = (logsumexp(logits, axis=1) - logits[:, 0]).mean() + cfg["ridge"] * (weights @ weights)
        gradient = (np.einsum("ij,ijk->k", probabilities, x) / len(x)
                    - x[:, 0].mean(0) + 2 * cfg["ridge"] * weights)
        return loss, gradient

    result = minimize(objective, np.zeros(len(FEATURE_NAMES)), jac=True, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Conditional metadata likelihood did not converge")
    return result.x, priors


def score_edges(candidates, queries, bank, weights, priors, cfg):
    values = np.zeros(candidates.owners.shape, dtype=np.float64)
    q, col = np.where(candidates.owners >= 0)
    refs = candidates.owners[q, col]
    for start in range(0, len(q), cfg["chunk_pairs"]):
        sl = slice(start, start + cfg["chunk_pairs"])
        values[q[sl], col[sl]] = features(queries[q[sl]], bank[refs[sl]], priors, cfg) @ weights
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite metadata evidence")
    return values


def statistics(bag):
    """Review-set summary (time spread, votes, rating, purchase status, length)."""
    return np.column_stack((np.log1p(np.ptp(bag[..., 0], axis=1)), bag[..., 1].mean(1),
                            bag[..., 2].mean(1), bag[..., 3].mean(1), bag[..., 4].mean(1),
                            bag[..., 2].std(1), (bag[..., 1] == 0).mean(1)))


def profile_predictions(x, ids, target, cfg):
    """Predict each catalog product's profile from labeled products in the other folds."""
    folds = np.random.default_rng(cfg["seed"]).permutation(x.shape[0]) % cfg["profile_folds"]
    result = np.empty((x.shape[0], target.shape[1]))
    for fold in range(cfg["profile_folds"]):
        use, predict = folds[ids] != fold, folds == fold
        learn, values = x[ids[use]], target[use]
        means = values.mean(0)
        for column in range(target.shape[1]):
            w, status, *_ = lsqr(learn, values[:, column]-means[column], damp=np.sqrt(cfg["profile_ridge"]),
                                 atol=cfg["profile_solver_tolerance"], btol=cfg["profile_solver_tolerance"])
            if status not in (0, 1, 2):
                raise ValueError("Profile ridge did not converge")
            result[predict, column] = means[column]+x[predict]@w
    return result


def store_residual(catalog, ids, residual, shrinkage):
    """Seller-level residual estimate, excluding a product's own review statistics."""
    stores = [p["store"].strip().casefold() for p in catalog]
    _, groups = np.unique(stores, return_inverse=True)
    group = groups[ids]
    total = np.zeros((groups.max()+1, residual.shape[1]))
    np.add.at(total, group, residual)
    count = np.bincount(group, minlength=len(total))
    amount, support = total[groups], count[groups]
    amount[ids] -= residual
    support[ids] -= 1
    adjustment = amount/(support[:, None]+shrinkage)
    adjustment[np.array([not s for s in stores])] = 0.
    return adjustment


def profile_scores(candidates, items, observed, predicted, residual, columns, degrees):
    """Multivariate Student-t log density using the held-out residual covariance."""
    covariance = np.atleast_2d(np.cov(residual[:, columns].T))
    if np.linalg.eigvalsh(covariance).min() <= 0.:
        raise ValueError("Profile residual covariance is singular")
    precision = np.linalg.inv(covariance)
    difference = observed[:, None, columns]-predicted[gather(items, candidates.columns)][:, :, columns]
    distance = np.einsum("...i,ij,...j->...", difference, precision, difference)
    return -(degrees+len(columns))*.5*np.log1p(distance/degrees)
