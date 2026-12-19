"""Reconstruct the development Top-10 using only candidate root categories and archived ranks."""

import argparse
from hashlib import sha256

import numpy as np
import torch

from .category_minority_dev import category_inputs, paired_stats, prefix, replay
from ..common.io import resolve, save_json, verify_originals


def ballot(categories, n_categories, weights=None):
    """Return the unique winning category and its share of the available voting weight."""
    rows, width = categories.shape
    weights = np.ones(width) if weights is None else np.asarray(weights)
    count = np.zeros((rows, n_categories), dtype=float)
    row, col = np.where(categories >= 0)
    np.add.at(count, (row, categories[row, col]), weights[col])
    mode = count.argmax(1)
    maximum = count[np.arange(rows), mode]
    unique = (count == maximum[:, None]).sum(1) == 1
    return mode, maximum / weights.sum(), unique


def rebuild(ordered, categories, winner, active, depth, *, first_slot=0, max_swaps=1,
            quota=None, same_category=True):
    """Replace the lowest eligible outsiders with the highest ranked permitted newcomers."""
    top, tail = ordered[:, :10], ordered[:, 10:depth]
    top_label, tail_label = categories[:, :10], categories[:, 10:depth]
    matches = top_label == winner[:, None]
    removable = ~matches & (np.arange(10) >= first_slot)
    if quota is None:
        removable &= top_label >= 0
    replacements = (tail_label == winner[:, None]) if same_category else np.ones_like(tail, dtype=bool)
    available = np.minimum(removable.sum(1), replacements.sum(1))
    if quota is None:
        want = np.minimum(available, max_swaps)
        infeasible = np.zeros(len(top), dtype=bool)
    else:
        required = np.maximum((~matches).sum(1)-quota, 0)
        infeasible = active & (available < required)
        want = np.where(infeasible, 0, required)
    want = np.where(active, want, 0)
    remove = removable & (np.cumsum(removable[:, ::-1], axis=1)[:, ::-1] <= want[:, None])
    take = replacements & (np.cumsum(replacements, axis=1) <= want[:, None])
    result = top.copy()
    result[remove] = tail[take]
    remaining = (~matches).sum(1)-want if same_category else None
    return result, infeasible, remaining


def examine(data, ordered, visible, roots, n_categories):
    fit, attached, gold = (data[k] for k in ("fit", "attached", "gold"))
    current = ordered[:, :10]
    depth_full = ordered.shape[1]
    votes = {
        "top10": ballot(roots[:, :10], n_categories),
        "top30": ballot(roots[:, :30], n_categories),
        "top30_rank_weighted": ballot(roots[:, :30], n_categories, 1/np.log2(np.arange(30)+2)),
        "ranks11_to30": ballot(roots[:, 10:30], n_categories),
        "references_top10": ballot(np.where(visible[:, :10], roots[:, :10], -1), n_categories),
    }
    report = {"control": paired_stats(current, current, gold, fit, attached), "variants": {},
              "voters": {name: {"unique_fit": int((unique & fit).sum()), "unique_assessment": int((unique & ~fit).sum())}
                         for name, (_, _, unique) in votes.items()}}
    cache = {}

    def run(voter, family, minimum, depth=30, *, gate=None, category_override=None, **options):
        mode, share, unique = votes[voter]
        active = unique & (share >= minimum) if gate is None else gate & unique & (share >= minimum)
        labels = roots if category_override is None else category_override
        result, infeasible, remaining = rebuild(ordered, labels, mode, active, depth, **options)
        if np.any((result != current) & (np.arange(10) < options.get("first_slot", 0))):
            raise ValueError("A trial replaced a protected high-rank slot")
        identity = sha256(result.tobytes()).hexdigest()
        if identity not in cache:
            cache[identity] = paired_stats(current, result, gold, fit, attached)
        name = f"{voter}_{family}_vote{minimum:g}_pool{depth}"
        row = {"voter": voter, "family": family, "min_vote_share": minimum, "promotion_depth": depth,
               "rankings_sha256": identity, **options, **{k: dict(v) for k, v in cache[identity].items()}}
        for split, mask in (("fit", fit), ("assessment", ~fit)):
            row[split]["eligible_queries"] = int((active & mask).sum())
            row[split]["quota_infeasible_queries"] = int((infeasible & mask).sum())
            if remaining is not None:
                row[split]["same_category_slots_after_on_eligible"] = int((10-remaining[active & mask]).sum())
        report["variants"][name] = row

    for voter in ("top10", "top30", "top30_rank_weighted", "ranks11_to30"):
        for quota in (0, 2):
            for depth in (30, depth_full):
                run(voter, f"quota{quota}", 0., depth, quota=quota)
            run(voter, f"quota{quota}_bottom3", .6, quota=quota, first_slot=7)
        for minimum in (.5, .6, .7, .8, .9):
            for first in (5, 7, 9):
                run(voter, f"one_from_rank{first+1}", minimum, first_slot=first)
            run(voter, "one_bottom3_next_ranked", minimum, first_slot=7, same_category=False)
        for minimum in (.6, .8):
            run(voter, "two_bottom3", minimum, first_slot=7, max_swaps=2)

    ten_mode, ten_share, ten_unique = votes["top10"]
    for voter in ("top30", "top30_rank_weighted", "ranks11_to30"):
        broad_mode, _, _ = votes[voter]
        for minimum in (.5, .6, .7):
            agrees = (broad_mode == ten_mode) & ten_unique & (ten_share >= .6)
            differs = (broad_mode != ten_mode) & ten_unique
            run(voter, "one_bottom3_agree_top10", minimum, first_slot=7, gate=agrees)
            run(voter, "one_bottom3_disagree_top10", minimum, first_slot=7, gate=differs)

    known_roots = np.where(visible, roots, -1)
    for minimum in (.3, .4, .5):
        _, known_share, _ = votes["references_top10"]
        strict = 20*known_share > visible[:, :10].sum(1)
        run("references_top10", "one_bottom3_exposed_only", minimum, first_slot=7,
            category_override=known_roots, gate=strict)

    selections = {}
    for family in sorted({config["family"] for config in report["variants"].values()}):
        candidates = [(name, variant) for name, variant in report["variants"].items() if variant["family"] == family]
        name, selected = min(candidates, key=lambda entry: (-entry[1]["fit"]["hits"], entry[1]["fit"]["changed_queries"], entry[0]))
        selections[family] = name if selected["fit"]["hits"] > report["control"]["fit"]["hits"] else "control"
    report["fit_selected_by_family"] = selections
    report["distinct_rankings_including_possible_control"] = len(cache)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-scores", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    originals = verify_originals()
    data, order, visible, hashes = replay(resolve(args.dev_scores), depth=500)
    print("Reproduced both 3x development controls.", flush=True)
    taxonomy, truth, predictions, head_hash, accuracy = category_inputs(data)
    roots = prefix(np.where(visible, truth[order], predictions[order]), taxonomy, 1)
    report = examine(data, order, visible, roots, taxonomy.sizes[0])
    report.update(original_files_verified=originals, head_sha256=head_hash, head_heldout_root_accuracy=accuracy["1"],
                  same_leaf_score_sha256=hashes, category_depth=1,
                  classification="Actual root labels only on simulated reference products; held-out model labels otherwise.",
                  control_description="0.86554 analogue; fit 706/1000 and assessment 703/1000")
    save_json(resolve(args.output), report)
    print(f"Compared {len(report['variants'])} root-category policies.", flush=True)


if __name__ == "__main__":
    main()
