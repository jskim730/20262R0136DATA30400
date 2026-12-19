"""Replay the incumbent and export successive postprocessing ablations from verified caches."""

import argparse
from collections import Counter
from hashlib import sha256

import numpy as np
import torch

from .category_minority_dev import category_inputs, paired_stats, prefix
from .qq_category_probe import adjustments, nearest_size
from .qq_positive_formula_export import read_ranking
from .qq_transfer import replay_precolumn, support
from .r2_qq_errors import load_dev
from .rank_recovery import read_test
from .same_leaf_challenger_audit import center, load_scores
from .same_leaf_rank10_export import load_result, logit_slopes
from ..common.io import check_hashes, file_sha256, read_json, resolve, save_json, verify_originals
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..postprocess.column_norm import top_ten
from ..postprocess.redesign import ablate, prepare_scores
from ..reranker.same_leaf_kaggle_prepare import BASELINE, BASELINE_SHA256


PARENTS = {
    "00_incumbent": "00_incumbent",
    "01_shared_leaf_priority": "00_incumbent",
    "01b_shared_root_priority": "01_shared_leaf_priority",
    "02_single_column": "01_shared_leaf_priority",
    "03_unified_boundary": "02_single_column",
    "04_pairwise_residual": "03_unified_boundary",
}


def gather(items, columns):
    return np.take_along_axis(items, columns, axis=1)


def membership(before, after, linked):
    """Counts changes in membership, which is the evaluated aspect of Recall@10."""
    removed = ~(before[:, :, None] == after[:, None, :]).any(2)
    added = ~(after[:, :, None] == before[:, None, :]).any(2)
    old_ref, new_ref = gather(linked, before), gather(linked, after)
    return {"changed_sets": int(removed.any(1).sum()), "changed_ordered_rows": int((before != after).any(1).sum()),
            "removed_reference": int((removed & old_ref).sum()), "removed_bare": int((removed & ~old_ref).sum()),
            "added_reference": int((added & new_ref).sum()), "added_bare": int((added & ~new_ref).sum()),
            "changed_slots_by_rank": (before != after).sum(0).tolist()}


def selected_items(items, columns):
    if (columns.shape != (len(items), 10) or (columns < 0).any() or (columns >= items.shape[1]).any()
            or (np.diff(np.sort(columns, axis=1), axis=1) == 0).any()):
        raise ValueError("Invalid or duplicate Top-500 column positions")
    products = gather(items, columns)
    if (np.diff(np.sort(products, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate product IDs in a submission")
    return products


def make_scores(items, pre, zero, prior, linked, size, plan, qq_cfg, config):
    return prepare_scores(items, pre+prior, pre-zero, linked, size, plan["column_strength"],
                          qq_cfg["qq_signed_weight"], config["boundary_depth"])


def dev_inputs(config, qq_cfg, catalog, train, return_folder):
    path = resolve(config["dev_run"])
    packet = path/"packet"
    check_hashes(packet, {"evaluate.npz": read_json(packet/"plan.json")["hashes"]["evaluate.npz"]})
    with np.load(packet/"evaluate.npz", allow_pickle=False) as archive:
        data = dict(archive.items())
    old, delta, hashes = load_scores(return_folder, data, read_json(path/"dev_delta_diagnostic.json"))
    plan, receipt, labels, _, items, linked, stages = load_dev(read_json(resolve(qq_cfg["replay"])))
    for a, b in ((data["items"], items), (data["queries"], labels["queries"]), (data["gold"], labels["gold"]),
                 (data["attached"], labels["attached"]), (data["top10"], top_ten(items, stages["qq"]))):
        if not np.array_equal(a, b):
            raise ValueError("Development scores and the QQ cache use different rows or ranks")
    if not np.array_equal(data["fit"], np.arange(len(items)) < plan["fit_queries"]):
        raise ValueError("Development fit and assessment partitions differ")
    indices = {row["item_id"]: i for i, row in enumerate(catalog)}
    ids = np.asarray([indices[row["item_id"]] for row in train])
    paths = [row["category_path"] for row in train]
    mask = np.ones(len(train), dtype=bool)
    mask[labels["queries"]] = False
    counts = Counter(paths[i] for i in np.flatnonzero(mask))
    category = qq_cfg["category"]
    groups = np.zeros(len(catalog), dtype=int)
    groups[ids] = nearest_size([counts[p] for p in paths], mask.mean(), category["groups"]["both"])
    if not (np.array_equal(ids[labels["queries"]], labels["gold"])
            and np.array_equal(groups, support(len(catalog), ids, paths))):
        raise ValueError("Development category support reconstruction failed")
    prior = adjustments(groups, category)["incumbent"][items]*linked
    scores = make_scores(items, stages["qq_precolumn"], stages["qq_zero_precolumn"], prior, linked,
                         len(catalog), plan, qq_cfg, config)
    scope = scores.recomputed.order
    observed = np.zeros(items.shape, dtype=bool)
    np.put_along_axis(observed, scope, gather(data["eligible"], scope), axis=1)
    if (observed & linked).any():
        raise ValueError("Same-leaf cache unexpectedly contains a referenced development candidate")
    correction = center(delta, observed)*data["slope"]
    sources = {"qq": receipt, "same_leaf_scores": hashes, "packet_sha256": file_sha256(packet/"evaluate.npz")}
    return data, items, linked, scores, observed, correction, old+delta, sources


def test_inputs(config, qq_cfg, catalog, train, test, returned, leaf_receipt):
    plan, cache, items, _, _, queries, products, qq_hash = read_test(catalog, test)
    product_rows = {item: i for i, item in enumerate(products)}
    sizes = support(len(products), np.asarray([product_rows[row["item_id"]] for row in train]),
                    [row["category_path"] for row in train])
    linked = sizes[items] > 0
    pre = replay_precolumn(qq_cfg["test_root"], plan, cache)
    zero = replay_precolumn(qq_cfg["test_root"], plan, cache, qq_weight=0.)
    prior = adjustments(sizes, qq_cfg["category"])["incumbent"][items]
    scores = make_scores(items, pre, zero, prior, linked, len(products), plan, qq_cfg, config)
    del pre, zero, prior
    if file_sha256(returned) != leaf_receipt["return_archive_sha256"]:
        raise ValueError("Returned test score archive differs from the archived rank-10 experiment")
    coordinates, old, new, receipt = load_result(returned, resolve(config["test_packet"]))
    scope = scores.recomputed.order
    bare = ~gather(linked, scope)
    for key, values in (("query_ids", queries), ("catalog_ids", products),
                        ("reviews", cache["orders"][:len(items), :3]),
                        ("top30", gather(items, scope)), ("bare", bare)):
        if not np.array_equal(coordinates[key], values):
            raise ValueError("Test same-leaf score coordinates differ: "+key)
    if receipt != leaf_receipt["score_receipt"]:
        raise ValueError("Test scoring receipt differs from the archived experiment")
    q, r = coordinates["query"], coordinates["rank"].astype(int)-1
    raw_delta = np.zeros(scope.shape, dtype=np.float64)
    raw_delta[q, r] = new.astype(np.float64)-old
    qq_fusion = (scope[:, :, None] == cache["top"][:, None, :]).any(2)
    values = center(raw_delta, bare)*logit_slopes(plan, qq_fusion)
    observed = np.zeros(items.shape, dtype=bool)
    correction = np.zeros(items.shape, dtype=np.float64)
    new_logits = np.zeros(items.shape, dtype=np.float64)
    columns = scope[q, r]
    observed[q, columns] = True
    correction[q, columns] = values[q, r]
    new_logits[q, columns] = new
    sources = {"qq_csv_sha256": qq_hash, "qq_plan_hashes": plan["hashes"],
               "qq_checkpoint_sha256": plan["qq_checkpoint_sha256"], "same_leaf_scores": receipt,
               "same_leaf_return_sha256": file_sha256(returned)}
    return items, linked, scores, observed, correction, new_logits, queries, products, sizes, sources


def archived(path, expected, ranking, queries, products, mapping):
    actual = read_ranking(path, expected, queries, products, mapping)
    if not np.array_equal(ranking, actual):
        raise ValueError(f"Failed to replay the ordered control: {path.name}")


def verify_dev_control(data, items, results, scores, old_leaf, root_record):
    fit, gold = data["fit"], data["gold"]
    for name, columns, expected in (
            ("core", scores.core.order[:, :10], (703, 699)),
            ("protected", scores.recomputed.order[:, :10], (703, 701)),
            ("same_leaf", old_leaf, (706, 703)),
            ("incumbent", results["00_incumbent"], (708, 704))):
        hits = (gather(items, columns) == gold[:, None]).any(1)
        if (int(hits[fit].sum()), int(hits[~fit].sum())) != expected:
            raise ValueError("Development control failed: "+name)
    control = gather(items, results["00_incumbent"])
    if sha256(control.tobytes()).hexdigest() != root_record["development"]["rankings_sha256"]:
        raise ValueError("Development ordered incumbent differs from archived ranking")


def subset_stats(before, after, gold, fit, complete):
    old = (before == gold[:, None]).any(1)
    new = (after == gold[:, None]).any(1)
    return {name: {"queries": int(mask.sum()), "before_hits": int((old & mask).sum()),
                   "after_hits": int((new & mask).sum()), "wins": int((new & ~old & mask).sum()),
                   "losses": int((old & ~new & mask).sum())}
            for name, fold in (("fit", fit), ("assessment", ~fit)) for mask in (fold & complete,)}


def development_records(data, items, linked, scores, results, details, complete):
    gold, fit, attached = data["gold"], data["fit"], data["attached"]
    ranked = {k: gather(items, v) for k, v in results.items()}
    baseline = ranked["00_incumbent"]
    records = {}
    for name, current in ranked.items():
        previous = PARENTS[name]
        records[name] = {
            "against_incumbent": paired_stats(baseline, current, gold, fit, attached),
            "against_previous": paired_stats(ranked[previous], current, gold, fit, attached),
            "complete_cache_against_previous": subset_stats(ranked[previous], current, gold, fit,
                                                            complete[name] & complete[previous]),
            "membership_vs_incumbent": membership(results["00_incumbent"], results[name], linked),
            "decision": details[name],
        }
    intermediates = {}
    base = gather(items, scores.recomputed.order[:, :10])
    for name, state in (("core", scores.core), ("qq_recomputed", scores.recomputed),
                        ("qq_single_column", scores.single_column)):
        intermediates[name] = paired_stats(base, gather(items, state.order[:, :10]), gold, fit, attached)
    return records, intermediates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/postprocess_redesign.json")
    parser.add_argument("--dev-scores", required=True)
    parser.add_argument("--test-return", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = resolve(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    config = read_json(resolve(args.config))
    qq_cfg = read_json(resolve(config["qq_config"]))
    leaf_path, root_path = (resolve(config[k]) for k in ("leaf_receipt", "root_receipt"))
    leaf_receipt, root_receipt = read_json(leaf_path), read_json(root_path)
    leaf_record = leaf_receipt["variants"]["3"]
    root_record = root_receipt["variants"][config["root_variant"]]
    if root_record["sha256"] != config["control_sha256"]:
        raise ValueError("Wrong incumbent receipt")
    originals = verify_originals()
    catalog, train = (load_raw_source(k)[0] for k in ("catalog", "train_gold"))
    print("Verified original inputs; rebuilding the development scores.", flush=True)
    data, items, linked, scores, observed, correction, new_logits, source = dev_inputs(
        config, qq_cfg, catalog, train, resolve(args.dev_scores))
    taxonomy, truth, predicted, head_hash, accuracy = category_inputs(data, catalog=catalog, train=train)
    if head_hash != root_receipt["head_sha256"]:
        raise ValueError("Category model differs from the archived incumbent")
    roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
    if (linked & (roots < 0)).any():
        raise ValueError("Missing known development category")
    results, details, complete, old_leaf = ablate(scores, linked, roots, observed, correction,
                                                  new_logits, taxonomy.sizes[0], config)
    verify_dev_control(data, items, results, scores, old_leaf, root_record)
    records, intermediates = development_records(data, items, linked, scores, results, details, complete)
    report = {"config": config, "config_sha256": file_sha256(resolve(args.config)),
              "original_files_verified": originals, "head_sha256": head_hash, "heldout_category_accuracy": accuracy,
              "development_sources": source, "development": records, "development_intermediates": intermediates,
              "paired_comparators": PARENTS, "exports": {}}
    save_json(output/"summary.json", report)
    print("Development (fit, assessment):", {
        k: tuple(r["against_incumbent"][s]["hits"] for s in ("fit", "assessment"))
        for k, r in records.items()}, flush=True)
    del data, items, linked, scores, observed, correction, new_logits, roots, results, details, complete, old_leaf

    test = load_raw_source("test_queries")[0]
    items, linked, scores, observed, correction, new_logits, queries, products, sizes, source = test_inputs(
        config, qq_cfg, catalog, train, test, resolve(args.test_return), leaf_receipt)
    if not np.array_equal(sizes > 0, truth >= 0):
        raise ValueError("Test reference visibility differs from the category labels")
    roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
    results, details, complete, old_leaf = ablate(scores, linked, roots, observed, correction,
                                                  new_logits, taxonomy.sizes[0], config)
    mapping = {item: i for i, item in enumerate(products)}
    for path, digest, columns in (
            (resolve(qq_cfg["control_csv"]), qq_cfg["control_sha256"], scores.core.order[:, :10]),
            (resolve(BASELINE), BASELINE_SHA256, scores.recomputed.order[:, :10]),
            (leaf_path.parent/leaf_record["file"], leaf_record["sha256"], old_leaf),
            (root_path.parent/root_record["file"], root_record["sha256"], results["00_incumbent"])):
        archived(path, digest, selected_items(items, columns), queries, products, mapping)
    print("Reproduced all four ordered test controls including 0.86564.", flush=True)
    report["test_sources"] = source
    report["test_intermediates"] = {
        "core_vs_qq_recomputed": membership(scores.core.order[:, :10], scores.recomputed.order[:, :10], linked),
        "single_column_vs_qq_recomputed": membership(scores.recomputed.order[:, :10],
                                                     scores.single_column.order[:, :10], linked)}
    for name, columns in results.items():
        previous = PARENTS[name]
        path = output/(name+".csv")
        validation = write_submission(path, queries, products, selected_items(items, columns))
        digest = file_sha256(path)
        if name == "00_incumbent" and digest != config["control_sha256"]:
            raise ValueError("Incumbent CSV SHA-256 differs")
        if name in ("01_shared_leaf_priority", "01b_shared_root_priority", "02_single_column",
                    "03_unified_boundary", "04_pairwise_residual"):
            parent = (scores.recomputed if name.startswith("01") else
                      scores.single_column if name.startswith("02") else scores.core)
            if not (columns[:, :, None] == parent.order[:, None, :]).any(2).all():
                raise ValueError("A boundary decision used a column outside the frozen scope")
        fully_scored = complete[name] & complete[previous]
        changed = (np.sort(columns, 1) != np.sort(results[previous], 1)).any(1)
        report["exports"][name] = {
            "file": path.name, "sha256": digest, "validation": validation,
            "against_incumbent": membership(results["00_incumbent"], columns, linked),
            "against_previous": membership(results[previous], columns, linked),
            "complete_cache_against_previous": {"queries": int(fully_scored.sum()),
                                                "changed_sets": int((changed & fully_scored).sum())},
            "decision": details[name],
        }
        print(name, report["exports"][name]["against_incumbent"]["changed_sets"], "changed sets vs incumbent",
              flush=True)
    save_json(output/"summary.json", report)


if __name__ == "__main__":
    main()
