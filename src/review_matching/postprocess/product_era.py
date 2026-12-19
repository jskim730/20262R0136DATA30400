"""Catalog text vectors and the out-of-fold estimate of each product's review year."""

from collections import Counter
import re

import numpy as np
from scipy.sparse.linalg import lsqr

from .review_memory import tfidf_rows, tfidf_vocabulary


def item_vectors(catalog, cfg):
    token = re.compile(r"\b\w\w+\b")
    bags = [Counter(token.findall(" ".join(p[k] for k in cfg["fields"]).lower())) for p in catalog]
    vocabulary, idf = tfidf_vocabulary(bags, cfg["min_df"], cfg["max_df"])
    return tfidf_rows(bags, vocabulary, idf)


def predict_year(x, ids, years, cfg):
    """Ridge on TF-IDF over catalog folds; a labeled product never fits its own year."""
    folds = np.random.default_rng(cfg["seed"]).permutation(x.shape[0]) % cfg["folds"]
    result = np.empty(x.shape[0], dtype=np.float64)
    for fold in range(cfg["folds"]):
        use = folds[ids] != fold
        y = years[use]
        if not y.size:
            raise ValueError("Empty training fold")
        weights, status, *_ = lsqr(x[ids[use]], y-y.mean(), damp=np.sqrt(cfg["ridge"]))
        if status not in (0, 1, 2):
            raise RuntimeError(f"Ridge solver did not converge: {status}")
        mask = folds == fold
        result[mask] = y.mean() + x[mask] @ weights
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite year estimate")
    return result
