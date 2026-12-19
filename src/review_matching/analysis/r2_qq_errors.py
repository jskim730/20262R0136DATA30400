"""Compare submission changes and labelled development errors without inferring test labels."""

import argparse

import numpy as np

from ..common.io import check_hashes, read_json, resolve, save_json, verify_originals
from ..data.loading import load_raw_source
from ..postprocess.calibration import METHOD, fused
from ..postprocess.column_norm import column_penalty, top_ten
from ..reranker.expansion_evaluation import fusion_inputs
from ..reranker.qq_boundary import load_arrays
from ..reranker.qq_boundary_kaggle import development_view
from .qq_product_rerank import paired_result, replay_development
from .submission_patterns import RUNS, compare_sets, load_predictions, recorded_submissions


def movement(before, after, ref_before, ref_after):
    common = before[:, :, None] == after[:, None, :]
    removed, added = ~common.any(2), ~common.any(1)
    return dict(compare_sets(before, after),
                removed_with_ref=int((ref_before & removed).sum()),
                added_with_ref=int((ref_after & added).sum()),
                before_ref_share=float(ref_before.mean()), after_ref_share=float(ref_after.mean()),
                rows_only_bare_swaps=int((added.any(1) & ~(ref_after & added).any(1)
                                          & ~(ref_before & removed).any(1)).sum()))


def audit_archive():
    records, names = recorded_submissions()
    predictions, archive = load_predictions(records)
    catalog = load_raw_source("catalog")[0]
    known = {row["item_id"] for row in load_raw_source("train_gold")[0]}
    ref = np.array([row["item_id"] in known for row in catalog])
    if ref.sum() != len(known):
        raise ValueError("Unknown training item")
    result = {"verified_files": len(predictions), "missing": sorted(set(records) - set(predictions)),
              "arms": {}, "changes": {}}
    for a, b in [("r2_full", "qq_one"), ("qq_zero", "qq_one"), ("qq_one", "qq_boundary"),
                 ("qq_one", "qq_five"), ("r2_raw", "r2_full")]:
        for k in (a, b):
            path = names[RUNS[k]]
            result["arms"][k] = dict(archive[path], path=path)
        before, after = [predictions[names[RUNS[k]]] for k in (a, b)]
        result["changes"][a + "_to_" + b] = movement(before, after, ref[before], ref[after])
    return result


def load_dev(cfg):
    root, returned, cache = [resolve(cfg[k]) for k in ("development", "predictions", "cache")]
    plan, inputs, labels, orders, items, final, _, pre = replay_development(
        root, returned, cache, include_precolumn=True)
    data = load_arrays(root / "packet/development.npz")
    tail = load_arrays(cache / "tail.npz")["scores"]
    rows, base, replacement, top, _, _ = development_view(plan, data, tail)
    raw = np.column_stack((data["head"], tail))
    order = np.argsort(-raw, axis=1, kind="stable")
    ref = np.take_along_axis(data["owners"], order, axis=1) >= 0
    if not (np.array_equal(items, rows) and
            np.array_equal(items, np.take_along_axis(data["candidates"], order, axis=1))):
        raise ValueError("R2 score order mismatch")

    def normalize(scores):
        values, penalty, _ = column_penalty(items, scores, plan["catalog_size"], 1.)
        return values - plan["column_strength"] * penalty

    zero = base.copy()
    np.put_along_axis(zero, top, replacement, axis=1)
    stages = {"rrf": -order, "raw": np.take_along_axis(raw, order, axis=1),
              "fusion": base, "r2": normalize(base), "qq_zero": normalize(zero), "qq_zero_precolumn": zero,
              "qq_precolumn": pre, "qq": final}
    if not all(np.isfinite(x).all() for x in stages.values()):
        raise ValueError("Nonfinite cached scores")
    return plan, inputs, labels, orders, items, ref, stages


def gold_rank(order, match):
    ranked = np.take_along_axis(match, order, axis=1)
    return np.where(ranked.any(1), ranked.argmax(1) + 1, order.shape[1] + 1)


def sensitivity(cfg, plan, labels):
    """Separate Top-200 R2 diagnostic. The saved alternatives vary reference visibility."""
    root = resolve(cfg["overlap_cache"])
    meta = read_json(root / "local_eval.json")
    check_hashes(root, {"local_eval.npz": meta["input_sha256"]})
    count = plan["fit_queries"]
    results = {}
    with np.load(root / "local_eval.npz") as cache:
        for rate in meta["options"]["assessment_overlaps"]:
            prefix = f"assessment_{round(100*rate)}_"
            gold, attached = cache[prefix+"gold"], cache[prefix+"attached"]
            if not np.array_equal(gold, labels["gold"][count:]):
                raise ValueError("Development splits differ")
            items, features = fusion_inputs(cache[prefix+"rows"], cache[prefix+"raw"],
                                            cache[prefix+"evidence"], plan["r2_temperature"], METHOD)
            logits = fused(features, tuple(map(np.asarray, plan["r2_fusion"]))) / plan["fusion_temperature"]
            values, penalty, _ = column_penalty(items, logits, plan["catalog_size"], 1.)
            order = np.argsort(-(values - plan["column_strength"] * penalty), axis=1, kind="stable")
            ranks = gold_rank(order, items == gold[:, None])
            ahead = np.arange(1, items.shape[1]+1)[None, :] < ranks[:, None]
            bare = np.take_along_axis(features[..., 2] == 0, order, axis=1)
            misses = (ranks > 10) & (ranks <= items.shape[1])
            results[str(rate)] = {"hits": int((ranks <= 10).sum()), "in_pool_misses": int(misses.sum()),
                                  "bare_in_pool_misses": int((misses & ~attached).sum()),
                                  "bare_with_ten_bare_ahead": int((misses & ~attached &
                                                                   ((bare & ahead).sum(1) >= 10)).sum())}
    return results


def offset_control(cfg, plan, labels, items, ref, stages):
    """Fit a single presence offset before recomputing column normalization for the entire cohort."""
    count = plan["fit_queries"]
    result = {}
    for arm, pre in (("r2", "fusion"), ("qq", "qq_precolumn")):
        hits = {}
        for shift in cfg["reference_offsets"]:
            values, penalty, _ = column_penalty(items, stages[pre]+shift*ref, plan["catalog_size"], 1.)
            ranked = top_ten(items, values - plan["column_strength"]*penalty)
            hits[shift] = (ranked == labels["gold"][:, None]).any(1)
        best = max(hits, key=lambda x: (hits[x][:count].sum(), -abs(x)))
        result[arm] = {"fit_hits": {str(k): int(v[:count].sum()) for k, v in hits.items()},
                       "selected": best, "assessment": paired_result(
                           hits[0][count:], hits[best][count:], labels["attached"][count:])}
    return result


def breakdown(items, ref, stages, gold, attached, depth):
    match = items == gold[:, None]
    present = match.any(1)
    if (match.sum(1) > 1).any() or not np.array_equal((match & ref).any(1), attached & present):
        raise ValueError("Gold or reference eligibility mismatch")
    orders = {k: np.argsort(-v, axis=1, kind="stable") for k, v in stages.items()}
    ranks = {k: gold_rank(order, match) for k, order in orders.items()}
    hit = {k: rank <= 10 for k, rank in ranks.items()}
    result = {}
    for k, order in orders.items():
        top_ref = np.take_along_axis(ref, order[:, :10], axis=1)
        result[k] = {"hits": int(hit[k].sum()), "top10_reference_share": float(top_ref.mean()),
                     "queries_predominantly_ref": int((top_ref.sum(1) > 5).sum())}
    for a, b in [("r2", "qq"), ("qq_zero", "qq"), ("raw", "r2")]:
        before, after = [top_ten(items, stages[k]) for k in (a, b)]
        flags = [np.take_along_axis(ref, orders[k][:, :10], axis=1) for k in (a, b)]
        result[a + "_to_" + b] = paired_result(hit[a], hit[b], attached) | movement(before, after, *flags)
    for arm in ("r2", "qq"):
        misses = ~hit[arm] & present
        # If only reference-bearing scores change, the other candidates retain their relative order.
        # Keep the existing column penalty fixed. No labelled policy is used for prediction.
        ranked_refs = np.take_along_axis(ref, orders[arm], axis=1)
        ahead = np.arange(1, items.shape[1]+1)[None, :] < ranks[arm][:, None]
        bare_ahead = (ahead & ~ranked_refs).sum(1)
        adjustable = ref & (np.argsort(orders["fusion"], axis=1) < depth)
        fixed_ahead = (ahead & ~np.take_along_axis(adjustable, orders[arm], axis=1)).sum(1)
        direct = (match & adjustable).any(1)
        for label, mask in (("bare", ~attached), ("ref", attached)):
            subset = mask & misses
            result[arm][label] = {
                "queries": int(mask.sum()), "hits": int((mask & hit[arm]).sum()),
                "outside": int((mask & ~present).sum()), "in_pool_misses": int(subset.sum()),
                "miss_bins": {f"{lo}-{hi}": int((subset & (ranks[arm] >= lo) & (ranks[arm] <= hi)).sum())
                              for lo, hi in [(11, 30), (31, 100), (101, items.shape[1])]},
                "direct_qq": int((subset & direct).sum()),
                "indirect_only_possible": int((subset & ~direct & (fixed_ahead < 10)).sum()),
                "blocked_at_current_depth": int((subset & ~direct & (fixed_ahead >= 10)).sum()),
                "ten_bare_ahead": int((subset & (bare_ahead >= 10)).sum()),
                "already_hit_before_column": int((subset & hit["fusion" if arm == "r2" else "qq_precolumn"]).sum()),
                "already_hit_raw": int((subset & hit["raw"]).sum()),
                "already_hit_rrf": int((subset & hit["rrf"]).sum()),
                "rrf_top200": int((subset & (ranks["rrf"] <= 200)).sum()),
                "median_bare_ahead": float(np.median(bare_ahead[subset])) if subset.any() else None,
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/r2_qq_errors.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = read_json(resolve(args.config))
    out = resolve(args.output)
    out.mkdir(parents=True, exist_ok=False)
    report = {"originals": verify_originals(), "config": cfg, "test": audit_archive()}
    plan, inputs, labels, _, items, ref, stages = load_dev(cfg)
    report["inputs"] = inputs
    report["reference_offset"] = offset_control(cfg, plan, labels, items, ref, stages)
    report["r2_top200_sensitivity"] = sensitivity(cfg, plan, labels)
    count = plan["fit_queries"]
    for name, sl in (("fit", slice(None, count)), ("assessment", slice(count, None))):
        report[name] = breakdown(items[sl], ref[sl], {k: v[sl] for k, v in stages.items()},
                                 labels["gold"][sl], labels["attached"][sl], plan["settings"]["qq_depth"])
    save_json(out / "summary.json", report)
    print("Saved", out / "summary.json")


if __name__ == "__main__":
    main()
