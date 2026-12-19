"""Assemble the test score matrices used by the boundary post-processing.

Inputs, all numeric and hash-pinned in the config:
  * the QQ plan: R2_FULL Top-500 candidates and fused scores, plus the Top-30 positions that
    query-to-query (QQ) reranker logits replace;
  * QQ logits for those pairs (one review rotation);
  * same-leaf scores: paired logits of the original and the adapted R2 for bare Top-30 candidates.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np

from ..common.io import check_hashes, file_sha256, read_json, resolve
from .calibration import frozen_logistic
from .column_norm import column_penalty


def gather(values, columns):
    return np.take_along_axis(values, columns, axis=1)


@dataclass
class Snapshot:
    order: np.ndarray        # [queries, depth] candidate columns: ten submitted slots, then the tail
    score_order: np.ndarray  # [queries, depth] candidate columns in score order


@dataclass
class Scores:
    global_score: np.ndarray   # local scores after column normalization
    qq_bonus: np.ndarray       # extra weight on positive QQ residuals (reference-bearing candidates only)
    core: Snapshot             # boundary state used by every decision
    recomputed: Snapshot       # Top-30 scope of the same-leaf scores
    local_score: np.ndarray
    column_strength: float


@dataclass
class TestInputs:
    items: np.ndarray        # [queries, 500] catalog rows of the candidates
    linked: np.ndarray       # candidate has training reviews (a reference)
    scores: Scores
    observed: np.ndarray     # candidate has same-leaf scores
    correction: np.ndarray   # centred same-leaf residual on the fusion scale
    new_logits: np.ndarray   # adapted-R2 logits
    queries: list
    products: list
    sizes: np.ndarray        # training products in each catalog row's category leaf


def load_qq(cfg):
    folder = resolve(cfg["qq_plan"])
    check_hashes(folder, {name: cfg["qq_plan_sha256"][name] for name in ("plan.json", "plan.npz", "ids.npz")})
    plan = read_json(folder / "plan.json")
    if plan["baseline_csv_sha256"] != cfg["r2full_submission_sha256"]:
        raise ValueError("The QQ plan was not built on the R2_FULL submission scores")
    with np.load(folder / "plan.npz", allow_pickle=False) as data:
        arrays = dict(data.items())
    with np.load(folder / "ids.npz", allow_pickle=False) as data:
        queries, products = data["query_ids"].tolist(), data["catalog_ids"].tolist()
    check_hashes(folder, {"logits.npz": cfg["qq_logits_sha256"]})
    with np.load(folder / "logits.npz", allow_pickle=False) as data:
        logits = data["logits"]
    if logits.shape != (plan["pairs"],) or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError("Invalid QQ logits")
    if np.any(arrays["other_mass"]):
        raise ValueError("Expected every test query in the column competition")
    return plan, arrays, logits, queries, products


def qq_precolumn(plan, arrays, logits, weight):
    """Fused Top-500 scores with centred QQ logits added to the Top-30 (before column normalization)."""
    centers = logits[arrays["centers"]].mean(axis=1, dtype=np.float64)
    active = arrays["targets"] >= 0
    delta = np.where(active, logits[arrays["targets"]] - centers[:, None], 0.)
    scores = arrays["baseline"].copy()
    np.put_along_axis(scores, arrays["top"], arrays["replacement"] + (weight*plan["qq_slope"])*delta, axis=1)
    return scores


def leaf_sizes(n, ids, paths):
    counts = Counter(paths)
    sizes = np.zeros(n, dtype=int)
    sizes[ids] = [counts[p] for p in paths]
    return sizes


def category_prior(sizes, cfg):
    """log(reference_size / leaf size) for large and small leaves, each with its own weight."""
    unit = np.zeros(len(sizes))
    linked = sizes > 0
    unit[linked] = np.log(cfg["reference_size"] / sizes[linked])
    return sum(weight * np.where(np.isin(sizes, cfg["groups"][name]), unit, 0.)
               for name, weight in cfg["weights"].items())


def protect_bare(items, incumbent, scores, linked):
    """Keep the incumbent bare items and fill its linked slots using new scores."""
    parent = np.argsort(-incumbent, axis=1, kind="stable")[:, :10]
    parent_linked = np.take_along_axis(linked, parent, axis=1)
    replacement = np.argsort(-np.where(linked, scores, -np.inf), axis=1, kind="stable")[:, :10]
    position = np.maximum(np.cumsum(parent_linked, axis=1)-1, 0)
    keep = np.where(parent_linked, np.take_along_axis(replacement, position, 1), parent)
    order = np.argsort(-np.take_along_axis(scores, keep, 1), axis=1, kind="stable")
    return np.take_along_axis(items, np.take_along_axis(keep, order, 1), 1)


def snapshot(score_order, top):
    """Keep the given ten slots and refill the tail by the frozen score order."""
    excluded = (score_order[:, :, None] == top[:, None, :]).any(2)
    depth = score_order.shape[1]-10
    keep = ~excluded & (np.cumsum(~excluded, axis=1) <= depth)
    if not (keep.sum(1) == depth).all():
        raise ValueError("The score ordering cannot fill the requested boundary depth")
    return Snapshot(np.column_stack((top, score_order[keep].reshape(len(top), depth))), score_order)


def prepare_scores(items, local, qq_delta, linked, size, strength, bonus_weight, depth):
    """Column-normalize the local scores and build the frozen boundary snapshots."""
    if not (items.shape == local.shape == qq_delta.shape == linked.shape):
        raise ValueError("Local scores, residuals and reference masks must align with candidates")
    if not np.isfinite(local).all() or not np.isfinite(qq_delta).all() or np.any(qq_delta[~linked] != 0):
        raise ValueError("Invalid local scores or QQ residuals")
    logits, penalty, _ = column_penalty(items, local, size, 1.)
    base = logits-strength*penalty
    bonus = (bonus_weight-1.)*np.maximum(qq_delta, 0.)
    logits, penalty, _ = column_penalty(items, local+bonus, size, 1.)
    recomputed = logits-strength*penalty
    positions = np.broadcast_to(np.arange(items.shape[1], dtype=np.int32), items.shape)

    def ordered(values):
        # Stable ordering follows original candidate columns, including exact ties.
        return np.argsort(-values, axis=1, kind="stable")[:, :depth].copy()

    core_order = ordered(base)
    revised = snapshot(ordered(recomputed), protect_bare(positions, base, recomputed, linked))
    return Scores(base, bonus, Snapshot(core_order, core_order), revised, local, strength)


def load_same_leaf(cfg):
    """Paired original/adapted R2 logits for the bare Top-30 candidates."""
    path = resolve(cfg["same_leaf_scores"])
    if file_sha256(path) != cfg["same_leaf_scores_sha256"]:
        raise ValueError("Same-leaf score archive differs from the pinned file")
    with ZipFile(path) as bundle:
        receipt = json.loads(bundle.read("score_receipt.json"))
        coordinates, scores = bundle.read("coordinates.npz"), bundle.read("test_scores.npz")
    if (receipt["coordinates_sha256"] != sha256(coordinates).hexdigest()
            or receipt["scores_sha256"] != sha256(scores).hexdigest()):
        raise ValueError("Same-leaf score archive is internally inconsistent")
    with np.load(BytesIO(coordinates), allow_pickle=False) as data:
        coordinates = dict(data.items())
    with np.load(BytesIO(scores), allow_pickle=False) as data:
        old, new = data["old"], data["new"]
    pairs = len(coordinates["query"])
    if any(s.shape != (pairs,) or s.dtype != np.float32 or not np.isfinite(s).all() for s in (old, new)):
        raise ValueError("Invalid or incomplete same-leaf scores")
    return coordinates, old, new


def center(values, mask):
    """Subtract each query's median over the masked entries."""
    result = np.zeros_like(values)
    for i in np.flatnonzero(mask.any(1)):
        where = mask[i]
        result[i, where] = values[i, where] - np.median(values[i, where])
    return result


def logit_slopes(cfg, plan, qq_fusion):
    """d(fused score)/d(CE logit) for candidates scored with and without the QQ fusion."""
    folder = resolve(cfg["calibration_run"])
    check_hashes(folder, {"r2full_dev.json": cfg["calibration_sha256"]})
    base, r2_temperature, base_temperature = frozen_logistic(folder)
    path = resolve(cfg["qq_fusion"])
    check_hashes(path.parent, {path.name: plan["weights_sha256"]})
    augmented = read_json(path)["augmented"]
    if (base_temperature != plan["r2_fusion_temperature"]
            or augmented["temperature"] != plan["qq_fusion_temperature"]):
        raise ValueError("Fusion temperatures differ from the QQ plan")
    qq = augmented["fusion"]
    base_slope = base[2][1]/base[1][1]/r2_temperature/base_temperature
    qq_slope = qq[2][1]/qq[1][1]/r2_temperature/augmented["temperature"]
    return np.where(qq_fusion, qq_slope, base_slope)


def test_inputs(cfg, catalog, train, test):
    plan, arrays, logits, queries, products = load_qq(cfg)
    if queries != [q["query_id"] for q in test] or products != [p["item_id"] for p in catalog]:
        raise ValueError("QQ plan differs from the raw query and product order")
    items = arrays["candidates"]
    rows = {item: i for i, item in enumerate(products)}
    sizes = leaf_sizes(len(products), np.asarray([rows[r["item_id"]] for r in train]),
                       [r["category_path"] for r in train])
    linked = sizes[items] > 0
    pre = qq_precolumn(plan, arrays, logits, 1.)
    zero = qq_precolumn(plan, arrays, logits, 0.)
    prior = category_prior(sizes, cfg["category_prior"])[items]
    scores = prepare_scores(items, pre+prior, pre-zero, linked, len(products), plan["column_strength"],
                            cfg["qq_bonus_weight"], cfg["boundary_depth"])
    del pre, zero, prior

    coordinates, old, new = load_same_leaf(cfg)
    scope = scores.recomputed.order
    for key, values in (("query_ids", queries), ("catalog_ids", products),
                        ("reviews", arrays["orders"][:len(items), :3]),
                        ("top30", gather(items, scope)), ("bare", ~gather(linked, scope))):
        if not np.array_equal(coordinates[key], values):
            raise ValueError("Same-leaf score coordinates differ: "+key)
    q, r = coordinates["query"], coordinates["rank"].astype(int)-1
    raw_delta = np.zeros(scope.shape, dtype=np.float64)
    raw_delta[q, r] = new.astype(np.float64)-old
    qq_fusion = (scope[:, :, None] == arrays["top"][:, None, :]).any(2)
    values = center(raw_delta, ~gather(linked, scope))*logit_slopes(cfg, plan, qq_fusion)
    observed = np.zeros(items.shape, dtype=bool)
    correction = np.zeros(items.shape, dtype=np.float64)
    new_logits = np.zeros(items.shape, dtype=np.float64)
    columns = scope[q, r]
    observed[q, columns] = True
    correction[q, columns] = values[q, r]
    new_logits[q, columns] = new
    return TestInputs(items, linked, scores, observed, correction, new_logits, queries, products, sizes)
