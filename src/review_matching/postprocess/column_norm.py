"""Column normalisation over the test-query score matrix and final top-ten selection."""

import numpy as np

from ..common.io import file_sha256


def checked_file(folder, summary, name):
    path = folder / name
    if file_sha256(path) != summary["artifact_sha256"][name]:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return path


def top_ten(rows, values):
    indices = np.argsort(-values, axis=1, kind="stable")[:, :10]
    return np.take_along_axis(rows, indices, axis=1)


def column_penalty(rows, scores, size, temperature, extra_mass=None):
    """Sparse [Q,K] softmax mass per item. Remove the current query's vote from its penalty."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    logits = scores.astype(np.float64) / temperature
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    mass = np.bincount(rows.ravel(), weights=weights.ravel(), minlength=size)
    bank = mass if extra_mass is None else mass + extra_mass
    return logits, np.log1p(np.maximum(bank[rows] - weights, 0.0)), mass
