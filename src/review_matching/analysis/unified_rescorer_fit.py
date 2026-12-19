"""One learned Top-D rescorer in place of the serial single-slot boundary exchanges.

The boundary chain (era swap, bare exchange, reference-metadata exchange and
bare-profile exchange) adds one hand-weighted signal at a time and changes at
most one slot per step. Here the same signals become per-candidate features of
one listwise linear model over the Top-D candidates of the post-QQ score. Its
Top-10 is the submission.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


FEATURES = ("base", "qq_bonus", "leaf_correction", "era_gap", "reference_metadata", "bare_profile",
            "root_share", "linked", "log_rank")


def gather(values, columns):
    return np.take_along_axis(values, columns, axis=1)


def candidate_columns(base, depth):
    """Top-D column positions of the frozen post-QQ score, best first."""
    return np.argsort(-base, axis=1, kind="stable")[:, :depth]


def centered(values, visible):
    """Subtract the mean over visible candidates of each query; zero elsewhere."""
    count = visible.sum(1, keepdims=True)
    mean = np.where(visible, values, 0.).sum(1, keepdims=True)/np.maximum(count, 1)
    return np.where(visible, values-mean, 0.)


@dataclass
class Signals:
    """Inputs on the full candidate matrix [queries, candidates]."""
    base: np.ndarray            # global score (fusion + CN + category prior) + QQ bonus
    qq_bonus: np.ndarray
    correction: np.ndarray      # centered same-leaf CE residual, zero where not scored
    era_gap: np.ndarray         # |query median year - predicted product year|
    linked: np.ndarray
    roots: np.ndarray           # top-level category of each candidate, -1 if unknown


def feature_tensor(signals, columns, reference, profile):
    """[Q, D, F] features. reference/profile are [Q, D] edge scores on `columns`."""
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
    offset: bool                # base kept at unit weight (an offset) instead of learned

    def score(self, x):
        z = (x-self.mean)/self.scale
        logits = z @ self.weights
        if self.offset:
            logits = logits+x[..., 0]
        return logits

    def as_dict(self, names=FEATURES):
        return {"offset": self.offset, "weights": dict(zip(names, self.weights.tolist())),
                "mean": dict(zip(names, self.mean.tolist())), "scale": dict(zip(names, self.scale.tolist()))}


def fit_listwise(x, truth, ridge, offset):
    """Softmax cross-entropy over each query's Top-D, only where the gold is present."""
    groups = truth.any(1)
    if not np.array_equal(truth[groups].sum(1), np.ones(groups.sum())):
        raise ValueError("Each training group needs exactly one gold candidate")
    x, truth = x[groups], truth[groups]
    flat = x.reshape(-1, x.shape[2])
    mean, scale = flat.mean(0), flat.std(0)
    scale[scale <= 0] = 1.
    z = (x-mean)/scale
    if offset:
        z[..., 0] = 0.
    base = x[..., 0] if offset else np.zeros(x.shape[:2])
    gold_z, gold_base = z[truth], base[truth]

    def loss(w):
        logits = base+z @ w
        p = softmax(logits, axis=1)
        value = (logsumexp(logits, axis=1)-gold_base-gold_z @ w).mean()+ridge*(w @ w)
        gradient = np.einsum("ij,ijk->k", p, z)/len(z)-gold_z.mean(0)+2*ridge*w
        return value, gradient

    start = np.zeros(z.shape[2])
    if not offset:
        start[0] = scale[0]     # begin at the incumbent base order
    result = minimize(loss, start, jac=True, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Listwise rescorer did not converge")
    return Rescorer(mean, scale, result.x, offset), int(groups.sum()), float(result.fun)


SEGMENTED = ("era_gap", "root_share", "log_rank", "leaf_correction")


def segment_features(x):
    """Give reference and bare candidates separate weights for the shared signals."""
    linked = x[..., FEATURES.index("linked")] > .5
    keep = [x[..., i] for i, name in enumerate(FEATURES) if name not in SEGMENTED]
    split = [x[..., FEATURES.index(n)]*mask for n in SEGMENTED for mask in (linked, ~linked)]
    return np.stack(keep+split, axis=2)


def segment_names():
    return tuple(n for n in FEATURES if n not in SEGMENTED)+tuple(
        f"{n}_{side}" for n in SEGMENTED for side in ("linked", "bare"))


def top_ten(columns, logits):
    order = np.argsort(-logits, axis=1, kind="stable")[:, :10]
    return gather(columns, order)
