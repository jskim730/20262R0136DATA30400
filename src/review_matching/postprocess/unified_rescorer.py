"""One listwise linear rescorer over the Top-30 of the post-QQ score.

Each candidate gets nine features: the post-QQ score (kept as an offset), the QQ bonus, the
same-leaf CE residual, the product-era gap, review-metadata evidence for reference candidates,
review-profile evidence for bare candidates, the share of the base Top-10 in its root category,
the reference flag and the log base rank. The weights, means and scales were fitted on the
development split (fit half, ridge 0.001) and are pinned in the config. The Top-10 of the
rescored list is the submission.
"""
from dataclasses import dataclass

import numpy as np

from .test_scores import gather

FEATURES = ("base", "qq_bonus", "leaf_correction", "era_gap", "reference_metadata", "bare_profile",
            "root_share", "linked", "log_rank")


def candidate_columns(base, depth):
    """Top-D column positions of the post-QQ score, best first."""
    return np.argsort(-base, axis=1, kind="stable")[:, :depth]


def centered(values, visible):
    """Subtract the mean over visible candidates of each query; zero elsewhere."""
    count = visible.sum(1, keepdims=True)
    mean = np.where(visible, values, 0.).sum(1, keepdims=True)/np.maximum(count, 1)
    return np.where(visible, values-mean, 0.)


@dataclass
class Signals:
    """Inputs on the full candidate matrix [queries, candidates]."""
    base: np.ndarray            # global score (fusion + column norm + category prior) + QQ bonus
    qq_bonus: np.ndarray
    correction: np.ndarray      # centred same-leaf CE residual, zero where not scored
    era_gap: np.ndarray         # |query median year - predicted product year|
    linked: np.ndarray
    roots: np.ndarray           # top-level category of each candidate, -1 if unknown


def feature_tensor(signals, columns, reference, profile):
    """[Q, D, F] features. reference/profile are [Q, D] evidence on `columns`."""
    linked = gather(signals.linked, columns)
    roots = gather(signals.roots, columns)
    top = roots[:, :10]
    share = ((roots[:, :, None] == top[:, None, :]) & (top[:, None, :] >= 0)).mean(2)
    rank = np.broadcast_to(-np.log1p(np.arange(columns.shape[1])), columns.shape)
    x = np.stack((gather(signals.base, columns), gather(signals.qq_bonus, columns),
                  gather(signals.correction, columns), -gather(signals.era_gap, columns),
                  centered(reference, linked), centered(profile, ~linked),
                  share, linked.astype(np.float64), rank), axis=2)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite rescorer feature")
    return x


@dataclass
class Rescorer:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    offset: bool                # the base score enters with unit weight

    @classmethod
    def from_config(cls, cfg):
        values = [np.array([cfg[k][f] for f in FEATURES], dtype=np.float64) for k in ("mean", "scale", "weights")]
        return cls(*values, bool(cfg["offset"]))

    def score(self, x):
        logits = ((x-self.mean)/self.scale) @ self.weights
        return logits+x[..., 0] if self.offset else logits


def top_ten(columns, logits):
    order = np.argsort(-logits, axis=1, kind="stable")[:, :10]
    return gather(columns, order)
