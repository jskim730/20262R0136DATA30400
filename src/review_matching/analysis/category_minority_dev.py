"""Measure the effect of replacing category outliers in the archived development Top-10."""

import argparse

import numpy as np
import torch

from .category_path_audit import ARCHIVE, reproduce_heads
from .r2_qq_errors import load_dev
from .same_leaf_challenger_audit import center, load_scores, paired_ranks, replays
from .same_leaf_rank10_export import rank10_rule
from ..common.io import check_hashes, file_sha256, read_json, resolve, save_json, verify_originals
from ..data.loading import load_raw_source
from ..data.split import PathTaxonomy
from ..postprocess.meta_evidence import bootstrap


def replay(downloads, depth=50, *, include_scores=False):
    root = resolve("runs/r2_same_leaf_colab_20261217")
    packet = root / "packet"
    check_hashes(packet, {"evaluate.npz": read_json(packet / "plan.json")["hashes"]["evaluate.npz"]})
    with np.load(packet / "evaluate.npz", allow_pickle=False) as archive:
        data = dict(archive.items())
    old, delta, hashes = load_scores(downloads, data, read_json(root / "dev_delta_diagnostic.json"))
    plan, _, labels, _, items, ref, stages = load_dev(read_json(resolve("configs/r2_qq_errors.json")))
    if not (np.array_equal(data["items"], items) and np.array_equal(data["queries"], labels["queries"])
            and np.array_equal(data["gold"], labels["gold"]) and np.array_equal(data["attached"], labels["attached"])):
        raise ValueError("The archived category and same-leaf inputs refer to different rows")
    base, final, scores = replays(data, plan, labels, items, ref, stages)["qq_086524"]
    ranks = paired_ranks(items, final, base)
    columns = np.argsort(ranks, axis=1)[:, :30]
    observed = data["eligible"] & (ranks <= 30)
    boost = center(delta, observed)*data["slope"]
    inputs = (np.take_along_axis(x, columns, axis=1)
              for x in (items, observed, old+delta, boost, scores, -stages["rrf"]))
    current, _ = rank10_rule(*inputs, 3.)
    hit = (current == data["gold"][:, None]).any(1)
    fit = data["fit"]
    if (int(hit[fit].sum()), int(hit[~fit].sum())) != (706, 703):
        raise ValueError("The archived 3x development control did not replay")
    ordered = np.argsort(paired_ranks(items, final, current), axis=1)[:, :depth]
    result = (data, np.take_along_axis(items, ordered, 1), np.take_along_axis(ref, ordered, 1), hashes)
    return (*result, np.take_along_axis(final, ordered, 1)) if include_scores else result


def category_inputs(data, *, catalog=None, train=None):
    if catalog is None:
        catalog, _ = load_raw_source("catalog")
    if train is None:
        train, _ = load_raw_source("train_gold")
    taxonomy_routes = resolve("data/raw/category_taxonomy.txt").read_text(encoding="utf-8-sig").splitlines()
    taxonomy = PathTaxonomy([row.split(" > ") for row in taxonomy_routes if row.strip()])
    train_leaf = taxonomy.leaf_ids([row["category_path"] for row in train])
    if len(np.unique(train_leaf)) != len(taxonomy.paths):
        raise ValueError("Training category labels differ from the supplied taxonomy")
    product_ids = {p["item_id"]: i for i, p in enumerate(catalog)}
    train_items = np.asarray([product_ids[r["item_id"]] for r in train])
    if not np.array_equal(train_items[data["queries"]], data["gold"]):
        raise ValueError("Category IDs differ from the archived gold")
    truth = np.full(len(catalog), -1, dtype=np.int32)
    truth[train_items] = train_leaf
    settings = read_json(resolve("configs/contriever_maxsim_server.json"))
    processed = {name+"_sha256": file_sha256(resolve(settings["data_dir"]) / f"{name}.json")
                 for name in ("catalog", "train_gold", "test_queries")}
    split, (_, (product_rows, posterior)), head_hash = reproduce_heads(
        resolve(ARCHIVE), taxonomy, train_leaf, settings, processed, data["queries"])
    predictions = np.full_like(truth, -1)
    predictions[product_rows] = posterior.argmax(1)
    heldout = np.asarray(split["valid"])
    accuracy = {str(depth): float((prefix(predictions[train_items[heldout]], taxonomy, depth)
                                  == prefix(train_leaf[heldout], taxonomy, depth)).mean()) for depth in range(1, 5)}
    return taxonomy, truth, predictions, head_hash, accuracy


def prefix(leaf, taxonomy, depth):
    return np.where(leaf >= 0, taxonomy.leaf_prefix[leaf, depth-1], -1)


def majority(top_categories):
    available = top_categories >= 0
    group = (top_categories[:, :, None] == top_categories[:, None, :]) & available[:, None, :]
    counts = group.sum(2)
    greatest = counts.argmax(1)
    rows = np.arange(len(top_categories))
    return top_categories[rows, greatest], counts[rows, greatest], available.sum(1)


def replace_outliers(ordered, categories, mode, active, first_slot=0, limit=10, depth=30, same_group=True):
    original, outsiders = ordered[:, :10], ordered[:, 10:depth]
    categories_top, categories_tail = categories[:, :10], categories[:, 10:depth]
    allowed = (categories_tail == mode[:, None]) if same_group else np.ones_like(outsiders, dtype=bool)
    candidates = active[:, None] & allowed
    removable = (active[:, None] & (categories_top >= 0) & (categories_top != mode[:, None])
                 & (np.arange(10) >= first_slot))
    removal_priority = np.cumsum(removable[:, ::-1], axis=1)[:, ::-1]
    remove = removable & (removal_priority <= np.minimum(limit, candidates.sum(1))[:, None])
    take = candidates & (np.cumsum(candidates, axis=1) <= remove.sum(1)[:, None])
    after = original.copy()
    after[remove] = outsiders[take]
    return after


def paired_stats(current, after, gold, fit, attached):
    before = (current == gold[:, None]).any(1)
    hit = (after == gold[:, None]).any(1)
    changed = after != current
    restored, lost = hit & ~before, before & ~hit
    result = {}
    for name, mask in (("fit", fit), ("assessment", ~fit)):
        row = {"hits": int((hit & mask).sum()), "restored": int((restored & mask).sum()), "lost": int((lost & mask).sum()),
               "changed_queries": int((changed.any(1) & mask).sum()), "replaced_slots": int(changed[mask].sum()),
               "restored_without_ref": int((restored & mask & ~attached).sum()),
               "lost_without_ref": int((lost & mask & ~attached).sum())}
        if name == "assessment" and (row["restored"] or row["lost"]):
            row["paired_ci95_pp"] = [round(100*x, 3) for x in bootstrap((hit.astype(float)-before)[mask], 3000, 42)]
        result[name] = row
    return result


def diagnose(ordered, visible, truth, predictions, taxonomy, data):
    current = ordered[:, :10]
    fit, attached, gold = (data[k] for k in ("fit", "attached", "gold"))
    known_categories = np.where(visible, truth[ordered], -1)
    combined = np.where(visible, truth[ordered], predictions[ordered])
    if (visible & (known_categories < 0)).any():
        raise ValueError("A simulated reference item has no training category label")
    base_hit = (current == gold[:, None]).any(1)
    ranked_gold = ordered == gold[:, None]
    report = {"control": paired_stats(current, current, gold, fit, attached), "composition": {}, "variants": {}}
    for depth in range(1, 5):
        exact_labels = prefix(known_categories, taxonomy, depth)
        labels = prefix(combined, taxonomy, depth)
        gold_path = prefix(truth[gold], taxonomy, depth)
        known_mode, known_count, exact_total = majority(exact_labels[:, :10])
        mode, count, supplied = majority(labels[:, :10])
        mixed_observed = supplied > count
        composition = {}
        for name, mask in (("fit", fit), ("assessment", ~fit)):
            known_mixed = (exact_total > known_count) & mask
            full = (supplied == 10) & mask
            mixed = mixed_observed & mask
            strict = (count >= 6) & mixed
            observed_gold_outlier = (ranked_gold[:, :10] & (labels[:, :10] >= 0)
                                     & (labels[:, :10] != mode[:, None])).any(1)
            same_in_tail = (ranked_gold[:, 10:30] & (labels[:, 10:30] == mode[:, None])).any(1)
            composition[name] = {
                "known_mixed_queries": int(known_mixed.sum()),
                "fully_categorized_uniform_queries": int((full & ~mixed).sum()),
                "mixed_queries": int(mixed.sum()),
                "incomplete_and_not_observed_mixed_queries": int((mask & ~full & ~mixed).sum()),
                "mean_outside_largest_group_in_complete_mixed_queries": float((10-count[full & mixed]).mean())
                if (full & mixed).any() else None,
                "strict_majority_mixed_queries": int(strict.sum()),
                "strict_majority_matching_true_gold_path": int((strict & (gold_path == mode)).sum()),
                "strict_majority_reachable_missed_gold_same_predicted_category_at_11_to_30": int((strict & same_in_tail).sum()),
                "strict_majority_current_hits_predicted_as_outlier": int((strict & base_hit & observed_gold_outlier).sum()),
                "outlier_distribution_complete": np.bincount(10-count[full], minlength=11).tolist(),
            }
        report["composition"][str(depth)] = composition
        for minimum in (6, 7, 8, 9):
            active = count >= minimum
            for family, first, limit in (("all", 0, 10), ("one_bottom3", 7, 1), ("rank10_only", 9, 1)):
                after = replace_outliers(ordered, labels, mode, active, first, limit)
                report["variants"][f"{family}_depth{depth}_majority{minimum}"] = paired_stats(current, after, gold, fit, attached)
        active = count >= 7
        for family, kwargs in (("wide50", {"depth": 50}), ("next_ranked", {"same_group": False})):
            after = replace_outliers(ordered, labels, mode, active, first_slot=7, limit=1, **kwargs)
            report["variants"][f"{family}_one_bottom3_depth{depth}_majority7"] = paired_stats(current, after, gold, fit, attached)
        confirmed = (known_count >= 3) & (2*known_count > exact_total)
        after = replace_outliers(ordered, exact_labels, known_mode, confirmed, first_slot=7, limit=1)
        report["variants"][f"known_only_one_bottom3_depth{depth}"] = paired_stats(current, after, gold, fit, attached)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-scores", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    originals = verify_originals()
    data, ordered, visible, hashes = replay(resolve(args.dev_scores))
    print("Verified the development controls and 3x replay.", flush=True)
    taxonomy, truth, predictions, head_hash, accuracy = category_inputs(data)
    report = diagnose(ordered, visible, truth, predictions, taxonomy, data)
    report.update(original_files_verified=originals, head_sha256=head_hash, head_heldout_prefix_accuracy=accuracy,
                  same_leaf_score_sha256=hashes,
                  policy_category_sources="Use raw category labels only on simulated reference items. Use held-out product-head predictions elsewhere.",
                  promotion_range="11-30 in the final development 3x ranking, or 11-50 for wide50")
    choices = sorted(report["variants"], key=lambda name: (-report["variants"][name]["fit"]["hits"],
                                                          report["variants"][name]["fit"]["changed_queries"], name))
    report["fit_selected"] = choices[0] if report["variants"][choices[0]]["fit"]["hits"] > report["control"]["fit"]["hits"] else "control"
    path = resolve(args.output)
    save_json(path, report)
    for name in choices[:6]:
        print(name, report["variants"][name], flush=True)
    print(f"Saved {len(choices)} paired comparisons to {path}.", flush=True)


if __name__ == "__main__":
    main()
