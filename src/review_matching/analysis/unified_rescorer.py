"""Development gate and test export for the unified Top-D rescorer.

Development replays the 0.87239 chain on the same rows (fit 730 / assessment 724)
and compares it with one listwise model fitted on the fit split. Test features use
the same signals as the public chain: 5:5 reference metadata in development units
(label-free 3:2 -> 5:5 scale from the 0.87219 receipt) and 5-review profiles.
"""
import argparse
from itertools import combinations
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .bare_catalog_era import bare_parent, pool_and_gate
from .category_minority_dev import category_inputs, paired_stats, prefix
from .metadata_followup import ce_gated_exchange, profile_predictions, profile_scores, statistics, store_residual
from .metadata_followup import candidate_columns as ranking_columns
from .postprocess_redesign import dev_inputs, membership, selected_items, test_inputs
from .qq_metadata import metadata
from .qq_positive_formula_export import read_ranking
from .qq_transfer import item_vectors, predict_year
from .r2_qq_errors import load_dev
from .reference_metadata_residual import old_model
from ..common.io import check_hashes, file_sha256, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..postprocess.overlap_evidence import median_years
from ..postprocess.reference_metadata import reference_pool, score_edges, select_reference_exchange
from .unified_rescorer_fit import (FEATURES, Signals, candidate_columns, feature_tensor, fit_listwise,
                                            gather, top_ten)
from ..reranker.overlap_split import review_orders


PROFILE_COLUMNS = np.arange(1, 7)


def configs(cfg):
    profile_cfg = read_json(resolve(cfg["profile_config"]))
    ref_cfg = read_json(resolve(profile_cfg["reference_config"]))
    final = read_json(resolve(ref_cfg["baseline_config"]))
    ec = read_json(resolve(final["era_config"]))
    redesign = read_json(resolve(read_json(resolve(ec["pairwise_config"]))["redesign_config"]))
    return SimpleNamespace(profile=profile_cfg, ref=ref_cfg, final=final, redesign=redesign,
                           qq=read_json(resolve(redesign["qq_config"])), era=read_json(resolve(ec["era_config"])),
                           locked=read_json(resolve(final["strength_result_record"]))["frozen_control_leaf_strength"],
                           receipt=read_json(resolve(profile_cfg["incumbent_run"])/"summary.json"))


def edges(columns, items, linked, owners, query_meta, bank, model, priors, ref_cfg):
    visible = gather(linked, columns)
    pool = SimpleNamespace(owners=np.where(visible, owners[gather(items, columns)], -1))
    if (pool.owners[visible] < 0).any():
        raise ValueError("Visible reference has no training row")
    return score_edges(pool, query_meta, bank, model, priors, ref_cfg)


def signals(scores, correction, query_year, year, items, linked, roots):
    return Signals(base=scores.global_score+scores.qq_bonus, qq_bonus=scores.qq_bonus, correction=correction,
                   era_gap=np.abs(query_year[:, None]-year[items]), linked=linked, roots=roots)


def arms(cfg):
    for offset in cfg["offset_arms"]:
        for ridge in cfg["ridges"]:
            yield f"{'offset' if offset else 'free'}_{ridge:g}", offset, ridge


def development(cfg, c, catalog, train, ids, owners, x_items, dev_scores, report):
    data, items, linked, scores, observed, correction, new_logits, sources = dev_inputs(
        c.redesign, c.qq, catalog, train, dev_scores)
    if sources != read_json(resolve(cfg["development_receipt"]))["sources"]:
        raise ValueError("Development inputs differ from the incumbent")
    taxonomy, truth, predicted, head, _ = category_inputs(data, catalog=catalog, train=train)
    if head != read_json(resolve(c.ref["baseline_receipt"]))["category_head_sha256"]:
        raise ValueError("Category head differs")
    roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
    q, gold, fit, attached = (data[k] for k in ("queries", "gold", "fit", "attached"))
    _, _, labels, orders, rows, ref, _ = load_dev(read_json(resolve(c.qq["replay"])))
    if not (np.array_equal(rows, items) and np.array_equal(labels["queries"], q)
            and np.array_equal(ref, linked) and np.array_equal(orders[q, :3], data["reviews"])):
        raise ValueError("Development review alignment differs")
    meta = metadata(train, orders)
    mask = np.ones(len(train), dtype=bool)
    mask[q] = False
    year = predict_year(x_items, ids[mask], median_years(train)[mask], c.era["era"], c.era["seed"])
    query_year = np.median(meta[q, :3, 0], axis=1)
    model, priors = old_model(c.receipt["development"]["model"])

    # Replay of the public 0.87239 chain on these rows.
    parent, bare_base = bare_parent(items, linked, scores, observed, correction, new_logits, roots, taxonomy,
                                    query_year, year, c.final, c.locked, c.redesign, len(catalog))
    rp = reference_pool(items, linked, parent, scores.global_score+scores.qq_bonus, owners, c.ref["depth"])
    accepted = select_reference_exchange(rp, score_edges(rp, meta[q, :3], meta[:, 3:], model, priors, c.ref),
                                         c.ref["strength"])
    pool, gate = pool_and_gate(items, linked, accepted, bare_base, observed, correction, new_logits, c.profile,
                               len(catalog))
    actual = statistics(meta[:, :3])
    target = np.mean([statistics(meta[:, i, :]) for i in combinations(range(5), 3)], axis=0)
    prediction = profile_predictions(x_items, ids[mask], target[mask], c.profile)
    adjusted = prediction+store_residual(catalog, ids[mask], target[mask]-prediction[ids[mask]],
                                         c.profile["store_shrinkage"])
    residual = actual[mask]-adjusted[ids[mask]]
    old = profile_scores(pool, items, actual[q], adjusted, residual, PROFILE_COLUMNS,
                         c.profile["profile_degrees_of_freedom"])
    control = ce_gated_exchange(pool, old, gate, c.profile["profile_strength"])
    control_items = selected_items(items, control)
    recorded = read_json(resolve(cfg["development_receipt"]))["profile"]["nondate_store"]["strict_0.25"]
    chain = paired_stats(selected_items(items, accepted), control_items, gold, fit, attached)
    if any(chain[k]["hits"] != recorded[k]["hits"] for k in ("fit", "assessment")):
        raise ValueError("The 0.87239 chain did not replay on development rows")
    print("Replayed 0.87239 chain on dev:", chain["fit"]["hits"], chain["assessment"]["hits"], flush=True)

    # Unified rescorer.
    columns = candidate_columns(scores.global_score+scores.qq_bonus, cfg["depth"])
    sig = signals(scores, correction, query_year, year, items, linked, roots)
    reference = edges(columns, items, linked, owners, meta[q, :3], meta[:, 3:], model, priors, c.ref)
    profile = profile_scores(SimpleNamespace(columns=columns), items, actual[q], adjusted, residual,
                             PROFILE_COLUMNS, c.profile["profile_degrees_of_freedom"])
    x = feature_tensor(sig, columns, reference, profile)
    truth_matrix = gather(items, columns) == gold[:, None]
    base_items = selected_items(items, columns[:, :10])
    report["development"] = {
        "feature_std": dict(zip(FEATURES, x.reshape(-1, x.shape[2]).std(0).tolist())),
        "chain_membership_vs_base": membership(columns[:, :10], control, linked),
        "sources": sources, "depth": cfg["depth"],
        "gold_within_depth": {k: int(truth_matrix[m].any(1).sum()) for k, m in (("fit", fit), ("assessment", ~fit))},
        "base_top10_vs_chain": paired_stats(base_items, control_items, gold, fit, attached),
        "arms": {}}
    best = None
    for name, offset, ridge in arms(cfg):
        rescorer, groups, loss = fit_listwise(x[fit], truth_matrix[fit], ridge, offset)
        chosen_columns = top_ten(columns, rescorer.score(x))
        result = selected_items(items, chosen_columns)
        versus = paired_stats(control_items, result, gold, fit, attached)
        report["development"]["arms"][name] = {"model": rescorer.as_dict(), "fit_groups": groups, "loss": loss,
                                               "vs_chain": versus,
                                               "membership_vs_chain": membership(control, chosen_columns, linked),
                                               "vs_base_top10": paired_stats(base_items, result, gold, fit, attached)}
        print(name, "fit/assessment hits:", versus["fit"]["hits"], versus["assessment"]["hits"],
              "(chain", chain["fit"]["hits"], chain["assessment"]["hits"], ")", flush=True)
        key = (versus["fit"]["hits"], offset, ridge)
        if best is None or key > best[0]:
            best = (key, name, offset, ridge, versus)
    _, name, offset, ridge, versus = best
    passed = versus["assessment"]["hits"] >= chain["assessment"]["hits"]
    report["development"].update(chain=chain, chosen=name, gate_passed=bool(passed))
    print("Chosen by fit:", name, "gate passed:", passed, flush=True)
    return name, offset, ridge, passed


def export_test(cfg, c, catalog, train, ids, owners, x_items, offset, ridge, dev_fit, output, report):
    """Refit on all development rows is not done: the fit-split model is exported as chosen."""
    test = load_raw_source("test_queries")[0]
    items, linked, scores, observed, correction, new_logits, queries, products, sizes, sources = test_inputs(
        c.redesign, c.qq, catalog, train, test, resolve(c.final["score_return"]),
        read_json(resolve(c.redesign["leaf_receipt"])))
    if sources != c.receipt["test"]["test_sources"]:
        raise ValueError("Test score sources differ from the incumbent")
    packet = resolve(c.redesign["dev_run"])/"packet"
    check_hashes(packet, {"evaluate.npz": read_json(packet/"plan.json")["hashes"]["evaluate.npz"]})
    with np.load(packet/"evaluate.npz", allow_pickle=False) as data:
        taxonomy, truth, predicted, _, _ = category_inputs(data, catalog=catalog, train=train)
    roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
    year = predict_year(x_items, ids, median_years(train), c.era["era"], c.era["seed"])
    query_year = median_years(test)
    meta = metadata(train, review_orders(len(train), c.ref["seed"]))
    test_orders = np.stack([np.random.default_rng([c.ref["seed"], 3, i]).permutation(5) for i in range(len(test))])
    test_meta = metadata(test, test_orders)
    model, priors = old_model(c.receipt["test"]["model"])
    scale = c.receipt["test"]["effective_strength"]/c.ref["strength"]
    columns = candidate_columns(scores.global_score+scores.qq_bonus, cfg["depth"])
    reference = scale*edges(columns, items, linked, owners, test_meta, meta, model, priors, c.ref)
    target = statistics(meta)
    prediction = profile_predictions(x_items, ids, target, c.profile)
    adjusted = prediction+store_residual(catalog, ids, target-prediction[ids], c.profile["store_shrinkage"])
    profile = profile_scores(SimpleNamespace(columns=columns), items, statistics(test_meta), adjusted,
                             target-adjusted[ids], PROFILE_COLUMNS, c.profile["profile_degrees_of_freedom"])
    x = feature_tensor(signals(scores, correction, query_year, year, items, linked, roots), columns, reference, profile)
    ranked = selected_items(items, top_ten(columns, dev_fit.score(x)))
    index = {p: i for i, p in enumerate(products)}
    incumbent = ranking_columns(items, read_ranking(resolve(cfg["incumbent_csv"]), cfg["incumbent_sha256"],
                                                    queries, products, index))
    path = output/"submission.csv"
    validation = write_submission(path, queries, products, ranked)
    report["test"] = {"feature_std": dict(zip(FEATURES, x.reshape(-1, x.shape[2]).std(0).tolist())),
                      "chain_membership_vs_base": membership(columns[:, :10], incumbent, linked),
                      "file": path.name, "sha256": file_sha256(path), "validation": validation,
                      "reference_scale": scale, "test_sources": sources,
                      "vs_087239": membership(incumbent, ranking_columns(items, ranked), linked),
                      "vs_base_top10": membership(columns[:, :10], ranking_columns(items, ranked), linked)}
    print("Exported", path, "changed sets vs 0.87239:", report["test"]["vs_087239"]["changed_sets"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/unified_rescorer.json")
    parser.add_argument("--dev-scores", required=True, help="Folder with the verified dev_old_0/dev_new_0 same-leaf logits")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--export-anyway", action="store_true", help="Write the test CSV even if the gate fails (diagnostic)")
    args = parser.parse_args()
    start = perf_counter()
    config = resolve(args.config)
    cfg = read_json(config)
    torch.set_num_threads(cfg["threads"])
    c = configs(cfg)
    output = run_directory(args.run_id)
    with lock_run(output):
        output.mkdir(parents=True, exist_ok=False)
        report = {"config": cfg, "config_sha256": file_sha256(config), "features": list(FEATURES),
                  "originals_verified": verify_originals()}
        catalog, train = (load_raw_source(k)[0] for k in ("catalog", "train_gold"))
        index = {p["item_id"]: i for i, p in enumerate(catalog)}
        ids = np.array([index[p["item_id"]] for p in train])
        owners = np.full(len(catalog), -1, dtype=int)
        owners[ids] = np.arange(len(train))
        x_items = item_vectors(catalog, c.era["era"])
        name, offset, ridge, passed = development(cfg, c, catalog, train, ids, owners, x_items,
                                                  resolve(args.dev_scores), report)
        report["development_elapsed_seconds"] = perf_counter()-start
        save_json(output/"summary.json", report)
        if not passed and not args.export_anyway:
            print("Gate failed: no test export.", flush=True)
            return
        arm = report["development"]["arms"][name]["model"]
        from ..postprocess.unified_rescorer import Rescorer
        dev_fit = Rescorer(np.array([arm["mean"][f] for f in FEATURES]), np.array([arm["scale"][f] for f in FEATURES]),
                           np.array([arm["weights"][f] for f in FEATURES]), arm["offset"])
        report["test_exported_after_gate"] = bool(passed)
        export_test(cfg, c, catalog, train, ids, owners, x_items, offset, ridge, dev_fit, output, report)
        report["elapsed_seconds"] = perf_counter()-start
        save_json(output/"summary.json", report)


if __name__ == "__main__":
    main()
