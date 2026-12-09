"""Sibling-review evidence for a candidate (time gap and text similarity) and its logistic fit."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


YEAR_MS = 365.25 * 86400 * 1000


def median_years(rows):
    return np.array([np.median([r["timestamp"] for r in row["reviews"]]) for row in rows],
                    dtype=np.float64) / YEAR_MS


def upper_tail(scores, picked):
    """-log10 of the share of each row's [B] scores that are >= each picked value [Q, K]."""
    ordered = np.sort(scores, axis=1)
    count = np.empty(picked.shape, dtype=np.int64)
    for i, (row, values) in enumerate(zip(ordered, picked)):
        count[i] = scores.shape[1] - np.searchsorted(row, values, side="left")
    return -np.log10(np.maximum(count, 1) / scores.shape[1])


def candidate_evidence(scores, gaps, reference):
    """Cosine, text tail, and time tail per candidate for one chunk of probes.

    scores and gaps are [Q, B] cosines and |median year differences| to every bank reference.
    reference [Q, K] holds each candidate's bank row, or -1 when it has none (zero evidence).
    """
    has = reference >= 0
    safe = np.maximum(reference, 0)
    cosine = np.take_along_axis(scores, safe, axis=1)
    text = upper_tail(scores, cosine)
    time = upper_tail(-gaps, np.take_along_axis(-gaps, safe, axis=1))
    return np.where(has, cosine, 0.0), np.where(has, text, 0.0), np.where(has, time, 0.0)


def fit_logistic(features, rows, gold, l2):
    """Calibrate item-level evidence on natural candidate pairs from the fit half."""
    valid = rows >= 0
    y = (rows == gold[:, None])[valid].astype(np.float64)
    evidence = features[valid]
    mean = evidence.mean(axis=0)
    scale = evidence.std(axis=0)
    scale[scale == 0] = 1.0
    evidence = (evidence - mean) / scale

    def loss(params):
        scores = evidence @ params[:-1] + params[-1]
        residual = expit(scores) - y
        cost = (np.logaddexp(0, scores) - scores * y).sum() + l2 / 2 * (params[:-1] @ params[:-1])
        gradient = np.r_[evidence.T @ residual + l2 * params[:-1], residual.sum()]
        return cost / len(y), gradient / len(y)

    fit = minimize(loss, np.zeros(features.shape[-1] + 1), jac=True, method="L-BFGS-B",
                   options={"gtol": 1e-9, "maxiter": 300, "ftol": 1e-12})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Logistic fit failed: {fit.message}")
    return mean, scale, fit.x
