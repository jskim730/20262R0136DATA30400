"""Factor the category adjustment into two disjoint effects at fixed strength."""

import argparse
from collections import Counter

import numpy as np
from scipy.special import softmax

from .qq_transfer import column, prior, replay_precolumn, support
from .r2_qq_errors import load_dev
from .rank_recovery import read_test
from .submission_patterns import recorded_submissions, score_grid
from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..postprocess.column_norm import top_ten
from ..postprocess.query_top30_pilot import difference


def adjustments(sizes, cfg):
    unit = prior(sizes, cfg["reference_size"])
    effects = {name: np.where(np.isin(sizes, groups), unit, 0.)
               for name, groups in cfg["groups"].items()}
    result = {name: cfg["scale"] * effect for name, effect in effects.items()}
    for name, weights in cfg.get("paired_scales", {}).items():
        if name in result or set(weights) != {"large", "small"}:
            raise ValueError("Expected a new arm with large and small coefficients")
        result[name] = weights["large"] * effects["large"] + weights["small"] * effects["small"]
    return result


def nearest_size(counts, fraction, levels):
    # A stratified 90% sample of 35 items contains 31 or 32, not exactly 31.5.
    allowed = np.asarray(sorted(set(levels)))
    return allowed[np.abs(np.asarray(counts)[:, None]/fraction - allowed).argmin(axis=1)]


def diagnostic(before, after, groups):
    result = {}
    for group in np.unique(groups):
        use = groups == group
        result[int(group)] = {"queries": int(use.sum()), "baseline": int(before[use].sum()),
                              "hits": int(after[use].sum()), "wins": int((use & ~before & after).sum()),
                              "losses": int((use & before & ~after).sum())}
    return {"hits": int(after.sum()), "baseline": int(before.sum()), "by_size": result}


def group_views(groups, scores, levels):
    if not np.isin(groups, levels).all():
        raise ValueError("Unclassified reference support")
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    top = np.take_along_axis(groups, order, axis=1)
    probs = softmax(scores, axis=1)
    return {
        "top1": (top[:, 0, None] == levels).astype(float),
        "top10": (top[:, :, None] == levels).mean(axis=1),
        "mass": np.column_stack([np.sum(probs*(groups == g), axis=1) for g in levels])
    }


def shift_diagnostic(dev_views, test_views, groups, levels, count):
    # Solve E_test[prediction] = sum_g p_test(g) E_dev[prediction | g].
    # Report impossible mixtures rather than silently clipping negative estimates.
    result = {"levels": levels.tolist(), "estimates": {}}
    for key, test in test_views.items():
        observed = test.mean(0)
        checks = {"test_prediction": observed.tolist()}
        for name, sl in (("fit", slice(None, count)), ("assessment", slice(count, None))):
            response = np.stack([dev_views[key][sl][groups[sl] == k].mean(0) for k in levels])
            estimate = np.linalg.lstsq(response.T, observed, rcond=None)[0]
            checks[name] = {"response": response.tolist(), "implied_shares": estimate.tolist(),
                            "feasible": bool((estimate >= 0).all() and (estimate <= 1).all()
                                             and np.allclose(estimate @ response, observed))}
        result["estimates"][key] = checks
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qq_category_probe.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = resolve(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = read_json(resolve(args.config))
    report = {"config": cfg, "originals": verify_originals()}
    catalog, train, test = [load_raw_source(k)[0] for k in ("catalog", "train_gold", "test_queries")]
    index = {row["item_id"]: j for j, row in enumerate(catalog)}
    ids = np.array([index[row["item_id"]] for row in train])
    paths = [r["category_path"] for r in train]
    sizes = support(len(catalog), ids, paths)
    plan, inputs, labels, _, items, ref, stages = load_dev(read_json(resolve(cfg["replay"])))
    q, gold, attached = (labels[key] for key in ("queries", "gold", "attached"))
    if not np.array_equal(gold, ids[q]):
        raise ValueError("Mismatched development query/product indices")
    # Project counts from only the 18k bank to 20k under the stratified split.
    # Never take the category of a candidate whose link is hidden in the probe.
    eligible = np.ones(len(train), dtype=bool)
    eligible[q] = False
    sample = Counter(paths[i] for i in np.flatnonzero(eligible))
    estimate = np.zeros(len(catalog), dtype=int)
    visible = np.unique(items[ref])
    lookup = dict(zip(ids, paths, strict=True))
    estimate[visible] = nearest_size([sample[lookup[i]] for i in visible],
                                     eligible.mean(), cfg["groups"]["both"])
    if not np.array_equal(estimate[visible], sizes[visible]):
        raise ValueError("Reference support reconstruction failed")
    count = plan["fit_queries"]
    before = (top_ten(items, stages["qq"]) == gold[:, None]).any(1)
    groups = np.where(attached, sizes[gold], 0)
    levels = np.unique(sizes)
    dev_views = group_views(estimate[items]*ref, stages["qq"], levels)
    report.update(dev=inputs, comparisons={})
    for name, delta in adjustments(estimate, cfg).items():
        pre = stages["qq_precolumn"] + delta[items] * ref
        scores = column(items, pre, len(catalog), plan["column_strength"])
        after = (top_ten(items, scores) == gold[:, None]).any(1)
        report["comparisons"][name] = {
            "fit": diagnostic(before[:count], after[:count], groups[:count]),
            "assessment": diagnostic(before[count:], after[count:], groups[count:])}

    records, _ = recorded_submissions()
    ticks = [next(iter(row["scores"])) for row in records.values()]
    report["archive"] = {"files": len(records), "distinct_scores": len(set(ticks)),
                         "grid": score_grid(ticks, len(test))}
    plan, data, items, incumbent, _, queries, products, digest = read_test(catalog, test)
    pre = replay_precolumn(cfg["test_root"], plan, data)
    if not np.array_equal(column(items, pre, len(index), plan["column_strength"]), incumbent):
        raise ValueError("Baseline replay failed")
    base = top_ten(items, incumbent)
    report["baseline_sha256"] = digest
    report["shift"] = shift_diagnostic(dev_views, group_views(sizes[items], incumbent, levels),
                                       groups, levels, count)
    best = np.sort(incumbent, axis=1)[:, -2:]
    first_group = sizes[base[:, 0]]
    report["top1_diagnostic"] = {}
    for threshold in cfg["gap_thresholds"]:
        mask = best[:, 1]-best[:, 0] >= threshold
        report["top1_diagnostic"][threshold] = {
            int(k): int(np.sum(mask & (first_group == k))) for k in np.unique(sizes)}
    rankings = {}
    for name, delta in adjustments(sizes, cfg).items():
        scores = column(items, pre+delta[items], len(index), plan["column_strength"])
        ranked = top_ten(items, scores)
        rankings[name] = ranked
        path = out/(name+".csv")
        report["comparisons"][name]["test"] = {
            "validation": write_submission(path, queries, products, ranked),
            "sha256": file_sha256(path), "file": path.name,
            "diff": difference(base, ranked)}
    report["overlap_changed_rows"] = int(np.logical_and.reduce([
        (np.sort(rankings[k], axis=1) != np.sort(base, axis=1)).any(1)
        for k in ("large", "small")]).sum())
    for name in cfg.get("paired_scales", {}):
        report["comparisons"][name]["test"]["vs_both"] = difference(rankings["both"], rankings[name])
    for name, expected in cfg.get("expected_sha256", {}).items():
        if report["comparisons"][name]["test"]["sha256"] != expected:
            raise ValueError(f"Control replay failed for {name}")
    save_json(out/"summary.json", report)
    for name, record in report["comparisons"].items():
        print(name, record["fit"]["hits"], record["assessment"], record["test"]["diff"]["same_top10_set"])


if __name__ == "__main__":
    main()
