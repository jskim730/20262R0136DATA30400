"""Compare column votes, category timing and QQ scale on the archived 0.86514 parent."""

import argparse
from collections import Counter

import numpy as np
from scipy.special import softmax

from .qq_category_probe import adjustments, nearest_size
from .qq_product_rerank import paired_result
from .qq_transfer import column, replay_precolumn, support
from .r2_qq_errors import load_dev
from .rank_recovery import read_test
from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..postprocess.column_norm import column_penalty, top_ten
from ..postprocess.query_top30_pilot import difference


def confidence_penalty(items, scores, size, mix):
    """Reduce diffuse votes while matching the total mass of the original votes."""
    if not 0 <= mix <= 1:
        raise ValueError("Expected a convex mixture of probability and squared probability")
    probability = softmax(scores, axis=1)
    square = probability ** 2
    square *= len(items) / square.sum()
    votes = (1-mix)*probability + mix*square
    bank = np.bincount(items.ravel(), weights=votes.ravel(), minlength=size)
    return np.log1p(np.maximum(bank[items]-votes, 0.))


def variants(items, pre, zero, offset, size, strength, cfg):
    scores = pre + offset
    _, penalty, _ = column_penalty(items, scores, size, 1.)
    yield "control", scores-strength*penalty
    for value in cfg["column_strengths"]:
        yield f"column_{value:g}", scores-value*penalty
    uncertain = confidence_penalty(items, scores, size, cfg["confidence_mix"])
    yield "confidence_votes", scores-strength*uncertain
    # Isolate category evidence from the probability used to compete for a product.
    _, no_prior_penalty, _ = column_penalty(items, pre, size, 1.)
    yield "category_after_column", scores-strength*no_prior_penalty
    delta = pre-zero
    for weight in cfg["qq_weights"]:
        values = zero + weight*delta + offset
        yield f"qq_{weight:g}", column(items, values, size, strength)
    gain = cfg["qq_signed_weight"]-1.
    yield "qq_positive", column(items, scores+gain*np.maximum(delta, 0.), size, strength)
    yield "qq_negative", column(items, scores+gain*np.minimum(delta, 0.), size, strength)


def collision(items, scores, size):
    winner = items[np.arange(len(items)), scores.argmax(1)]
    n = np.bincount(winner, minlength=size)
    _, penalty, _ = column_penalty(items, scores, size, 1.)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    return {"queries": len(items), "queries_sharing_top1": int((n[winner] > 1).sum()),
            "top10_mean_penalty": float(np.take_along_axis(penalty, order, 1).mean())}


def protect_bare(items, incumbent, scores, linked):
    """Keep the incumbent bare items and fill its linked slots using new scores."""
    parent = np.argsort(-incumbent, axis=1, kind="stable")[:, :10]
    parent_linked = np.take_along_axis(linked, parent, axis=1)
    replacement = np.argsort(-np.where(linked, scores, -np.inf), axis=1, kind="stable")[:, :10]
    position = np.maximum(np.cumsum(parent_linked, axis=1)-1, 0)
    keep = np.where(parent_linked, np.take_along_axis(replacement, position, 1), parent)
    # Order the selected membership by the same new scores as the other arms.
    order = np.argsort(-np.take_along_axis(scores, keep, 1), axis=1, kind="stable")
    return np.take_along_axis(items, np.take_along_axis(keep, order, 1), 1)


def make_rankings(items, pre, zero, offset, size, strength, cfg, linked):
    control = None
    for name, values in variants(items, pre, zero, offset, size, strength, cfg):
        if name == "control":
            control = values
        yield name, top_ten(items, values)
        if name == "qq_positive":
            yield "qq_positive_keep_bare", protect_bare(items, control, values, linked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qq_postprocess_086514.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = resolve(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = read_json(resolve(args.config))
    originals = verify_originals()
    catalog, train, test = [load_raw_source(k)[0] for k in ("catalog", "train_gold", "test_queries")]
    size = len(catalog)
    positions = {row["item_id"]: i for i, row in enumerate(catalog)}
    ids = np.array([positions[row["item_id"]] for row in train])
    paths = [row["category_path"] for row in train]
    sizes = support(size, ids, paths)
    category = cfg["category"]
    plan, receipt, labels, _, items, ref, stages = load_dev(read_json(resolve(cfg["replay"])))
    q, gold, attached = (labels[k] for k in ("queries", "gold", "attached"))
    if not np.array_equal(ids[q], gold):
        raise ValueError("Development label mapping failed")
    mask = np.ones(len(train), dtype=bool)
    mask[q] = False
    sample = Counter(paths[i] for i in np.flatnonzero(mask))
    estimated = np.zeros(size, dtype=int)
    estimated[ids] = nearest_size([sample[p] for p in paths], mask.mean(), category["groups"]["both"])
    if not np.array_equal(sizes, estimated):
        raise ValueError("Expected the same support groups in the development simulation")
    dev_prior = adjustments(estimated, category)["incumbent"][items]*ref
    pre = stages["qq_precolumn"]
    zero = stages["qq_zero_precolumn"]
    count = plan["fit_queries"]
    report = {"config": cfg, "inputs": receipt, "originals_verified": originals,
              "development": {}, "exports": {},
              "dev_competition": collision(items, pre+dev_prior, size)}
    ref_hits = None
    strength = plan["column_strength"]
    for name, ranked in make_rankings(items, pre, zero, dev_prior, size, strength, cfg, ref):
        hit = (ranked == gold[:, None]).any(1)
        if ref_hits is None:
            ref_hits = hit
        report["development"][name] = {
            "fit_hits": int(hit[:count].sum()),
            "assessment": paired_result(ref_hits[count:], hit[count:], attached[count:])}
    save_json(out/"summary.json", report)
    print("Development", {k: (r["fit_hits"], r["assessment"]["hits"])
                           for k, r in report["development"].items()}, flush=True)
    plan, data, items, _, _, queries, products, _ = read_test(catalog, test)
    pre = replay_precolumn(cfg["test_root"], plan, data)
    zero = replay_precolumn(cfg["test_root"], plan, data, qq_weight=0.)
    prior = adjustments(sizes, category)["incumbent"][items]
    report["test_competition"] = collision(items, pre+prior, size)
    base = None
    strength = plan["column_strength"]
    for name, ranked in make_rankings(items, pre, zero, prior, size, strength, cfg, sizes[items]>0):
        path = out/(name+".csv")
        validation = write_submission(path, queries, products, ranked)
        digest = file_sha256(path)
        if name == "control":
            if digest != cfg["control_sha256"] or digest != file_sha256(resolve(cfg["control_csv"])):
                raise ValueError("Failed to replay the 0.86514 submission")
            base = ranked
        changes = difference(base, ranked)
        ref_slots_old = int(np.count_nonzero(sizes[base]))
        ref_slots_new = int(np.count_nonzero(sizes[ranked]))
        report["exports"][name] = {"sha256": digest, "validation": validation,
                                   "file": path.name, "changed_sets": len(queries)-changes["same_top10_set"],
                                   "changed_top1": len(queries)-changes["same_top1"],
                                   "referenced_slots_delta": ref_slots_new-ref_slots_old}
    save_json(out/"summary.json", report)


if __name__ == "__main__":
    main()
