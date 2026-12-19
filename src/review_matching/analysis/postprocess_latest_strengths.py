"""Matched one-factor strength sweeps starting from the selected 0.86635 policy."""

import argparse
from collections import defaultdict

import numpy as np
import torch

from .category_minority_dev import category_inputs, paired_stats, prefix
from .postprocess_redesign import archived, dev_inputs, membership, selected_items, subset_stats, test_inputs
from .qq_transfer import item_vectors, predict_year
from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..postprocess.era import compare_era_policies
from ..postprocess.overlap_evidence import median_years
from ..postprocess.redesign import coverage
from ..reranker.overlap_split import take_reviews


def sweep(items, linked, scores, observed, correction, new_logits, roots, root_count,
          q_year, p_year, arms, frozen_strength, redesign):
    grouped = defaultdict(list)
    for name, (leaf, era) in arms.items():
        grouped[leaf].append((name, era))
    results = {}
    parent = None
    for leaf, group in grouped.items():
        control, _, outputs = compare_era_policies(
            items, linked, scores, observed, correction, new_logits, roots, root_count, q_year, p_year,
            {"frozen_refs": [weight for _, weight in group]}, leaf, redesign,
            frozen_control_strength=frozen_strength)
        if parent is None:
            parent = control
        elif not np.array_equal(control, parent):
            raise ValueError("An arm altered the locked QQ/root arbitration")
        for name, weight in group:
            results[name] = outputs[("frozen_refs", weight)]
    base = results["00_control"][0]
    for columns, _ in results.values():
        if not np.array_equal(columns[:, :9], base[:, :9]):
            raise ValueError("Changing an earlier slot would confound the strength experiment")
        diff = membership(base, columns, linked)
        if diff["added_reference"] or diff["removed_reference"]:
            raise ValueError("The reference-preserving strength experiment changed a linked item")
    return parent, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/postprocess_latest_strengths.json")
    parser.add_argument("--dev-scores", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = resolve(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    cfg = read_json(resolve(args.config))
    final = read_json(resolve(cfg["final_config"]))
    base_cfg = read_json(resolve(final["era_config"]))
    previous = read_json(resolve(base_cfg["control_run"])/"summary.json")
    control_record = previous["exports"][base_cfg["control_variant"]]
    accepted_path = resolve(final["result_record"])
    accepted = read_json(accepted_path)
    selected = final["selected_policy"]
    leaf, era = base_cfg["control_leaf_strength"], final["era_weight"]
    if (selected != "frozen_refs" or accepted["exports"][selected]["sha256"] != final["submission_sha256"]
            or accepted["development"][selected]["selected_weight"] != era
            or control_record["sha256"] != base_cfg["control_sha256"]):
        raise ValueError("The accepted strength configuration differs from its receipt")
    pairwise = read_json(resolve(base_cfg["pairwise_config"]))
    redesign = read_json(resolve(pairwise["redesign_config"]))
    qq_cfg = read_json(resolve(redesign["qq_config"]))
    era_cfg = read_json(resolve(base_cfg["era_config"]))
    leaf_receipt = read_json(resolve(redesign["leaf_receipt"]))
    arms = {"00_control": (leaf, era)}
    arms.update({f"pairwise_{v:g}x": (v, era) for v in cfg["pairwise_strengths"] if v != leaf})
    arms.update({f"era_{v:g}": (leaf, v) for v in cfg["era_strengths"] if v != era})
    if any(not np.isfinite(v) or v < 0 for values in arms.values() for v in values):
        raise ValueError("Expected finite nonnegative strengths")
    report = {"config": cfg, "config_sha256": file_sha256(resolve(args.config)), "control": final,
              "frozen_control_leaf_strength": leaf, "arms": {k: {"pairwise": v[0], "era": v[1]} for k, v in arms.items()},
              "originals_verified": verify_originals(), "exports": {}}
    catalog, train = (load_raw_source(k)[0] for k in ("catalog", "train_gold"))
    ids_by_item = {row["item_id"]: i for i, row in enumerate(catalog)}
    ids = np.array([ids_by_item[row["item_id"]] for row in train])
    train_years = median_years(train)
    print("Rebuilding catalog TF-IDF and the archived development scores.", flush=True)
    x = item_vectors(catalog, era_cfg["era"])
    data, items, linked, scores, observed, correction, new_logits, sources = dev_inputs(
        redesign, qq_cfg, catalog, train, resolve(args.dev_scores))
    taxonomy, truth, predicted, head_hash, _ = category_inputs(data, catalog=catalog, train=train)
    if head_hash != previous["head_sha256"]:
        raise ValueError("Category head differs from the control")
    roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
    mask = np.ones(len(train), dtype=bool)
    mask[data["queries"]] = False
    p_year = predict_year(x, ids[mask], train_years[mask], era_cfg["era"], era_cfg["seed"])
    q_year = median_years([take_reviews(train[q], r) for q, r in zip(data["queries"], data["reviews"])])
    report["development_sources"] = sources
    report["head_sha256"] = head_hash
    parent, results = sweep(items, linked, scores, observed, correction, new_logits, roots, taxonomy.sizes[0],
                            q_year, p_year, arms, leaf, redesign)
    base = selected_items(items, results["00_control"][0])
    gold, fit, attached = (data[k] for k in ("gold", "fit", "attached"))
    baseline = paired_stats(base, base, gold, fit, attached)
    expected = accepted["development"][selected]["grid"][str(era)]["stats"]
    if any(baseline[k]["hits"] != expected[k]["hits"] for k in ("fit", "assessment")):
        raise ValueError("Development baseline did not replay 0.86635")
    complete, report["development_cache_coverage"] = coverage(scores.core, linked, observed)
    report["development"] = {}
    for name, (columns, counts) in results.items():
        ranked = selected_items(items, columns)
        report["development"][name] = {"stats": paired_stats(base, ranked, gold, fit, attached),
                                       "complete_cache": subset_stats(base, ranked, gold, fit, complete),
                                       "membership": membership(results["00_control"][0], columns, linked),
                                       "decision": counts}
    for family in ("pairwise", "era"):
        choices = ["00_control", *(name for name in arms if name.startswith(family+"_"))]
        index = 0 if family == "pairwise" else 1
        best = max(choices, key=lambda k: (report["development"][k]["stats"]["fit"]["hits"],
                                           -abs(arms[k][index]-arms["00_control"][index])))
        report.setdefault("fit_selected", {})[family] = best
    save_json(output/"summary.json", report)
    print("Development fit / assessment:", {k: tuple(v["stats"][s]["hits"] for s in ("fit", "assessment"))
                                           for k, v in report["development"].items()}, flush=True)
    print("Fit selected", report["fit_selected"], flush=True)
    del data, items, linked, scores, observed, correction, new_logits, roots, results, base, parent

    test = load_raw_source("test_queries")[0]
    items, linked, scores, observed, correction, new_logits, queries, products, sizes, sources = test_inputs(
        redesign, qq_cfg, catalog, train, test, resolve(final["score_return"]), leaf_receipt)
    if not np.array_equal(sizes > 0, truth >= 0):
        raise ValueError("Test reference visibility differs from the control")
    roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
    p_year = predict_year(x, ids, train_years, era_cfg["era"], era_cfg["seed"])
    parent, results = sweep(items, linked, scores, observed, correction, new_logits, roots, taxonomy.sizes[0],
                            median_years(test), p_year, arms, leaf, redesign)
    mapping = {item: i for i, item in enumerate(products)}
    archived(resolve(base_cfg["control_run"])/control_record["file"], base_cfg["control_sha256"],
             selected_items(items, parent), queries, products, mapping)
    base = results["00_control"][0]
    archived(accepted_path.parent/accepted["exports"][selected]["file"], final["submission_sha256"],
             selected_items(items, base), queries, products, mapping)
    report["test_control_replayed"] = True
    report["test_sources"] = sources
    report["test"] = {}
    for name, (columns, counts) in results.items():
        diff = membership(base, columns, linked)
        report["test"][name] = {"membership": diff, "decision": counts}
        if name == "00_control" or diff["changed_sets"] == 0:
            continue
        path = output/(name+".csv")
        validation = write_submission(path, queries, products, selected_items(items, columns))
        report["exports"][name] = {"file": path.name, "sha256": file_sha256(path), "validation": validation}
        print(name, diff["changed_sets"], "changed test rows", flush=True)
    save_json(output/"summary.json", report)


if __name__ == "__main__":
    main()
