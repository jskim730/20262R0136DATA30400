"""Reference-only metadata matching on the frozen 0.86826 submission."""

import argparse
from dataclasses import dataclass, replace
from shutil import copyfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
import torch

from ..analysis.category_minority_dev import category_inputs, paired_stats, prefix
from ..analysis.postprocess_latest_strengths import sweep
from ..analysis.postprocess_redesign import dev_inputs, gather, membership, selected_items, test_inputs
from ..analysis.qq_metadata import metadata, same_leaf_pairs
from ..analysis.qq_positive_formula_export import read_ranking
from ..analysis.qq_transfer import item_vectors, predict_year
from ..analysis.r2_qq_errors import load_dev
from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..reranker.overlap_split import review_orders, take_reviews
from .bare_selection import competition_delta, earlier_boundary_pairs, select_exchanges
from .overlap_evidence import median_years


FEATURE_NAMES = ("helpful_kernel", "rating_predictive", "verified_predictive", "length_kernel")


def categorical_priors(meta):
    reviews = meta.reshape(-1, 5)
    return [{v: float(np.mean(reviews[:, field] == v)) for v in values}
            for field, values in ((2, (1, 2, 3, 4, 5)), (3, (0, 1)))]


def features(query, reference, priors, cfg):
    """[pairs, Q, 5] and [pairs, R, 5] -> four date-free match features."""
    gap = np.abs(query[:, :, None, :] - reference[:, None, :, :])

    def kernel(field, width):
        return (logsumexp(-gap[..., field] / width, axis=2)
                - np.log(reference.shape[1])).mean(1)

    def predictive(field, prior):
        mass = cfg["categorical_prior_mass"]
        return sum((query[..., field] == v).mean(1)
                   * np.log(((reference[..., field] == v).sum(1) + mass * p)
                            / (reference.shape[1] + mass)) for v, p in prior.items())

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


@dataclass
class ReferencePool:
    columns: np.ndarray       # [queries, 10 + depth], submitted slots followed by score-ranked challengers
    owners: np.ndarray        # training row or -1 for bare/duplicate endpoints
    gap: np.ndarray           # [queries, 10, depth], nonnegative incumbent score advantage


def reference_pool(items, linked, current, base, owners, depth):
    order = np.argsort(-base, axis=1, kind="stable")[:, :depth]
    columns = np.column_stack((current, order))
    outside = ~(order[:, :, None] == current[:, None, :]).any(2)
    visible = gather(linked, columns)
    visible[:, 10:] &= outside
    mapped = np.where(visible, owners[gather(items, columns)], -1)
    if (mapped[visible] < 0).any():
        raise ValueError("Visible reference has no training row")
    values = gather(base, columns)
    gap = np.maximum(values[:, :10, None] - values[:, None, 10:], 0.)
    return ReferencePool(columns, mapped, gap)


def score_edges(pool, queries, bank, weights, priors, cfg):
    """Score only the available reference edges; Q and R may be 3:2 or 5:5."""
    values = np.zeros(pool.owners.shape, dtype=np.float64)
    q, col = np.where(pool.owners >= 0)
    refs = pool.owners[q, col]
    for start in range(0, len(q), cfg["chunk_pairs"]):
        sl = slice(start, start + cfg["chunk_pairs"])
        values[q[sl], col[sl]] = features(queries[q[sl]], bank[refs[sl]], priors, cfg) @ weights
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite metadata evidence")
    return values


def select_reference_exchange(pool, evidence, strength):
    """At most one positive-margin reference-for-reference exchange per query."""
    if strength < 0. or not np.isfinite(strength) or evidence.shape != pool.owners.shape:
        raise ValueError("Invalid exchange strength or evidence")
    reference = pool.owners >= 0
    allowed = reference[:, :10, None] & reference[:, None, 10:]
    improvement = evidence[:, None, 10:] - evidence[:, :10, None]
    margins = np.where(allowed, strength * improvement - pool.gap, -np.inf)
    flat = margins.reshape(len(evidence), -1)
    best = flat.argmax(1)
    slot, challenger = np.divmod(best, margins.shape[2])
    q = np.arange(len(evidence))
    active = flat[q, best] > 0.
    result = pool.columns[:, :10].copy()
    result[q[active], slot[active]] = pool.columns[q[active], challenger[active] + 10]
    return result


def calibrate_full_bags(full, subset, visible):
    """Label-free, equal-query-weight scale matching on within-reference contrasts.

    The target is the mean 3:2 score over review rotations, in the units of the
    development model. Subtracting query means removes irrelevant offsets.
    """
    count = visible.sum(1, keepdims=True)
    normalizer = np.maximum(count, 1)

    def centered(values):
        mean = np.where(visible, values, 0.).sum(1, keepdims=True) / normalizer
        return np.where(visible, values - mean, 0.)

    x, y = centered(full), centered(subset)
    xx = float((x*x / normalizer).sum())
    yy = float((y*y / normalizer).sum())
    xy = float((x*y / normalizer).sum())
    if min(xx, yy, xy) <= 0. or not np.isfinite([xx, yy, xy]).all():
        raise ValueError("Unidentifiable or nonpositive full-bag calibration")
    return {"scale": xy/xx, "contrast_correlation": xy/np.sqrt(xx*yy),
            "queries_with_multiple_references": int((count >= 2).sum()),
            "full_to_subset_rms_ratio": np.sqrt(xx/yy)}


def check_exchange(items, linked, before, after):
    original_reference = gather(linked, before)
    if (not np.array_equal(original_reference, gather(linked, after))
            or not np.array_equal(before[~original_reference], after[~original_reference])
            or ((before != after).sum(1) > 1).any()):
        raise ValueError("Reference exchange changed a protected slot or exceeded its cap")
    selected_items(items, after)
    return membership(before, after, linked)


def model_record(weights, priors, n):
    return {"training_products": int(n), "weights": dict(zip(FEATURE_NAMES, weights.tolist())),
            "rating_prior": priors[0], "verified_prior": priors[1]}


def development(catalog, train, ids, owners, paths, final, redesign, qq, era, locked, cfg, dev_scores):
    data, items, linked, scores, observed, correction, new_logits, sources = dev_inputs(
        redesign, qq, catalog, train, dev_scores)
    taxonomy, truth, predicted, head_hash, _ = category_inputs(data, catalog=catalog, train=train)
    if head_hash != read_json(resolve(cfg["baseline_receipt"]))["category_head_sha256"]:
        raise ValueError("Development category head differs from the incumbent")
    roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
    q, gold, attached, fit = (data[k] for k in ("queries", "gold", "attached", "fit"))
    mask = np.ones(len(train), dtype=bool)
    mask[q] = False
    product_year = predict_year(item_vectors(catalog, era["era"]), ids[mask], median_years(train)[mask],
                                era["era"], era["seed"])
    query_year = median_years([take_reviews(train[i], r) for i, r in zip(q, data["reviews"])])
    leaf, weight = final["pairwise_strength"], final["era_weight"]
    _, parents = sweep(items, linked, scores, observed, correction, new_logits, roots, taxonomy.sizes[0],
                       query_year, product_year, {"00_control": (leaf, weight)}, locked, redesign)
    parent = parents["00_control"][0]
    pairs = earlier_boundary_pairs(items, parent, linked, scores, observed, correction, new_logits,
                                   query_year, product_year, leaf, weight)
    delta, utility_delta, _ = competition_delta(items, pairs, scores, correction, query_year,
                                                product_year, leaf, weight, len(catalog))
    mix = final["competition_mix"]
    current = select_exchanges(parent, replace(pairs, margin=pairs.margin+mix*delta,
                               utility=pairs.utility+mix*utility_delta), final["boundary_max_swaps"],
                               final["boundary_min_margin"])
    incumbent = selected_items(items, current)
    baseline = paired_stats(incumbent, incumbent, gold, fit, attached)
    recorded = read_json(resolve(final["competition_result_record"]))["development"][final["competition_variant"]]
    if any(baseline[k]["hits"] != recorded[k]["hits"] for k in ("fit", "assessment")):
        raise ValueError("The development incumbent did not reproduce the 0.86826 policy")

    _, _, labels, orders, rows, ref, _ = load_dev(read_json(resolve(qq["replay"])))
    if not (np.array_equal(rows, items) and np.array_equal(q, labels["queries"])
            and np.array_equal(ref, linked) and np.array_equal(data["reviews"], orders[q, :3])):
        raise ValueError("Reference metadata and development score identities differ")
    meta = metadata(train, orders)
    training = np.flatnonzero(mask)
    weights, priors = fit_matcher(meta, training, paths, cfg)
    pool = reference_pool(items, linked, current, scores.global_score+scores.qq_bonus, owners, cfg["depth"])
    values = score_edges(pool, meta[q, :3], meta[:, 3:], weights, priors, cfg)
    if not np.array_equal(select_reference_exchange(pool, values, 0.), current):
        raise ValueError("Zero-strength control differs from the incumbent")
    results = select_reference_exchange(pool, values, cfg["strength"])
    changes = check_exchange(items, linked, current, results)
    metrics = paired_stats(incumbent, selected_items(items, results), gold, fit, attached)
    if any(metrics[k][v] for k in ("fit", "assessment")
           for v in ("restored_without_ref", "lost_without_ref")):
        raise ValueError("The reference-only exchange changed bare-gold correctness")
    print("Development (fit, assessment):", [baseline[k]["hits"] for k in ("fit", "assessment")],
          "->", [metrics[k]["hits"] for k in ("fit", "assessment")], flush=True)
    return {"sources": sources, "baseline": baseline, "result": metrics, "membership": changes,
            "model": model_record(weights, priors, len(training))}, orders


def export(output, cfg, final, catalog, train, owners, paths, orders, redesign, qq, baseline_path):
    test = load_raw_source("test_queries")[0]
    items, linked, scores, _, _, _, queries, products, sizes, sources = test_inputs(
        redesign, qq, catalog, train, test, resolve(final["score_return"]),
        read_json(resolve(redesign["leaf_receipt"])))
    receipt = read_json(resolve(cfg["baseline_receipt"]))
    if receipt["test_sources"] != sources or receipt["submission_sha256"] != cfg["baseline_sha256"]:
        raise ValueError("Archived score inputs differ from the verified 0.86826 replay")
    original = read_ranking(baseline_path, cfg["baseline_sha256"], queries, products,
                            {item: i for i, item in enumerate(products)})
    current = np.empty_like(original)
    for start in range(0, len(items), 512):
        sl = slice(start, start+512)
        match = items[sl, :, None] == original[sl, None, :]
        if not np.all(match.sum(1) == 1):
            raise ValueError("The frozen submission has an item outside its archived candidate pool")
        current[sl] = match.argmax(1)
    pool = reference_pool(items, linked, current, scores.global_score+scores.qq_bonus, owners, cfg["depth"])
    del scores
    meta = metadata(train, orders)
    query_orders = np.stack([np.random.default_rng([cfg["seed"], 3, i]).permutation(5) for i in range(len(test))])
    test_meta = metadata(test, query_orders)
    weights, priors = fit_matcher(meta, np.arange(len(train)), paths, cfg)
    full = score_edges(pool, test_meta, meta, weights, priors, cfg)
    rotated = np.zeros_like(full)
    for rotation in range(cfg["calibration_rotations"]):
        query = np.roll(test_meta, rotation, axis=1)[:, :3]
        bank = np.roll(meta, rotation, axis=1)[:, 3:]
        rotated += score_edges(pool, query, bank, weights, priors, cfg) / cfg["calibration_rotations"]
    calibration = calibrate_full_bags(full, rotated, pool.owners >= 0)
    strength = cfg["strength"] * calibration["scale"]
    selected = select_reference_exchange(pool, full, strength)
    change = check_exchange(items, linked, current, selected)
    if not np.array_equal(select_reference_exchange(pool, full, 0.), current):
        raise ValueError("Zero-strength test prediction differs from the submission")
    result = selected_items(items, selected)
    if not np.array_equal(selected_items(items, current), original):
        raise ValueError("Control column reconstruction does not reproduce the target CSV")
    # Diagnostics of score-scale transfer; only the fixed calibrated 5:5 arm is exported.
    unscaled = select_reference_exchange(pool, full, cfg["strength"])
    subset = select_reference_exchange(pool, rotated, cfg["strength"])
    groups = {str(size): {"before": int((sizes[original] == size).sum()),
                          "after": int((sizes[result] == size).sum())}
              for size in np.unique(sizes)}
    path = output/"submission.csv"
    validation = write_submission(path, queries, products, result)
    return {"model": model_record(weights, priors, len(train)), "test_sources": sources,
            "review_counts": [5, 5], "scored_reference_pairs": int((pool.owners >= 0).sum()),
            "calibration": calibration, "effective_strength": strength, "membership": change,
            "reference_group_slots": groups,
            "unscaled_full_changed_queries": int((unscaled != current).any(1).sum()),
            "rotated_subset_changed_queries": int((subset != current).any(1).sum()),
            "calibrated_full_subset_disagreement": int((selected != subset).any(1).sum()),
            "zero_strength_control_verified": True, "validation": validation,
            "submission_sha256": file_sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/reference_metadata_086826.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dev-scores", required=True, help="Folder with verified same-leaf development scores")
    parser.add_argument("--baseline-csv", help="Optional path to the exact 0.86826 file")
    parser.add_argument("--student-id", help="Also write <student-id>_final.csv")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.student_id is not None and not args.student_id.isalnum():
        parser.error("Use positive CPU threads and an alphanumeric student ID")
    torch.set_num_threads(args.cpu_threads)
    config_path = resolve(args.config)
    cfg = read_json(config_path)
    final = read_json(resolve(cfg["baseline_config"]))
    if final["submission_sha256"] != cfg["baseline_sha256"] or final["public_recall_at_10"] != 0.86826:
        raise ValueError("Use the pinned 0.86826 configuration")
    baseline_path = resolve(args.baseline_csv or cfg["baseline_csv"])
    if file_sha256(baseline_path) != cfg["baseline_sha256"]:
        raise ValueError("Control submission hash differs")
    ec = read_json(resolve(final["era_config"]))
    redesign = read_json(resolve(read_json(resolve(ec["pairwise_config"]))["redesign_config"]))
    qq = read_json(resolve(redesign["qq_config"]))
    era = read_json(resolve(ec["era_config"]))
    locked = read_json(resolve(final["strength_result_record"]))["frozen_control_leaf_strength"]
    output = run_directory(args.run_id)
    with lock_run(output):
        if output.exists():
            raise FileExistsError(output)
        report = {"config": cfg, "config_sha256": file_sha256(config_path),
                  "originals_verified": verify_originals(), "baseline_sha256": cfg["baseline_sha256"]}
        catalog, train = (load_raw_source(k)[0] for k in ("catalog", "train_gold"))
        index = {p["item_id"]: i for i, p in enumerate(catalog)}
        ids = np.array([index[p["item_id"]] for p in train])
        owners = np.full(len(catalog), -1, dtype=np.int32)
        owners[ids] = np.arange(len(train))
        paths = [p["category_path"] for p in train]
        print("Reproducing the 0.86826 development policy.", flush=True)
        report["development"], orders = development(catalog, train, ids, owners, paths, final, redesign,
                                                    qq, era, locked, cfg, resolve(args.dev_scores))
        if not np.array_equal(orders, review_orders(len(train), cfg["seed"])):
            raise ValueError("Development and test reference review permutations differ")
        output.mkdir(parents=True, exist_ok=False)
        save_json(output/"summary.json", report)
        print("Refitting metadata on all training products and scoring 5:5 review pairs.", flush=True)
        report["test"] = export(output, cfg, final, catalog, train, owners, paths, orders, redesign,
                                qq, baseline_path)
        save_json(output/"summary.json", report)
        if args.student_id:
            copyfile(output/"submission.csv", output/f"{args.student_id}_final.csv")
        print("Verified submission:", report["test"]["validation"],
              "SHA-256", report["test"]["submission_sha256"], flush=True)


if __name__ == "__main__":
    main()
