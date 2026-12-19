"""CPU catalog-format and review-year distribution ablations on 0.87239.

The incumbent's text scores and reference decisions stay frozen. The new model
predicts residual review profiles from observable catalog formatting. Year
distributions replace the old median-gap term in the last CE-gated bare exchange.
"""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import combinations
import re
import string
from time import perf_counter

import numpy as np
import lightgbm as lgb
import torch

from .category_minority_dev import category_inputs, paired_stats, prefix
from .metadata_followup import (candidate_columns, ce_gated_exchange, profile_predictions,
                                profile_scores, statistics, store_residual)
from .postprocess_latest_strengths import sweep
from .postprocess_redesign import dev_inputs, gather, membership, selected_items, test_inputs
from .qq_metadata import metadata
from .qq_positive_formula_export import read_ranking
from .qq_transfer import item_vectors, predict_year
from .r2_qq_errors import load_dev
from .reference_metadata_residual import old_model
from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..postprocess.bare_selection import earlier_boundary_pairs, competition_delta, select_exchanges
from ..postprocess.overlap_evidence import median_years
from ..postprocess.reference_metadata import reference_pool, score_edges, select_reference_exchange
from ..reranker.overlap_split import review_orders


WORD = re.compile(r"\w+")
YEAR = re.compile(r"(?<!\d)(?:19[89]\d|20[012]\d)(?!\d)")
FORMAT_CHARACTERS = "-/:;!.,()[]&+%\"'™®|"
FORMAT_TERMS = ("pack", "warranty", "compatible", "new", "inch", "gift", "quality", "customer")


def field_format(value):
    """Surface form only, with explicit calendar years found in the catalog."""
    words = WORD.findall(value)
    counts = Counter(value)
    characters = max(1, len(value))
    n = max(1, len(words))
    years = [int(y) for y in YEAR.findall(value)]
    lower = value.casefold()
    return [np.log1p(len(value)), np.log1p(len(words)), len(set(words))/n, len(set(value))/characters,
            sum(t.isupper() for t in words)/n, sum(t.istitle() for t in words)/n,
            sum(t.islower() for t in words)/n, sum(len(t) >= 9 for t in words)/n,
            sum(any(c.isdigit() for c in t) for t in words)/n,
            sum(v for c, v in counts.items() if c.isdigit())/characters,
            sum(v for c, v in counts.items() if ord(c) > 127)/characters,
            sum(v for c, v in counts.items() if c in string.punctuation)/characters,
            sum(v for c, v in counts.items() if c.isspace())/characters,
            characters/n, np.log1p(value.count("\n")), np.log1p(value.count("  ")),
            float(bool(value) and value[0].isupper()), float(value.endswith(".")),
            np.log1p(len(years)), max(years, default=0), min(years, default=0),
            *[counts[c]/characters for c in FORMAT_CHARACTERS],
            *[np.log1p(lower.count(t)) for t in FORMAT_TERMS]]


def catalog_format(catalog):
    stores = [p["store"].strip().casefold() for p in catalog]
    frequencies = Counter(stores)
    rows = []
    for p, seller in zip(catalog, stores):
        title, features, description = (p[k] for k in ("title", "features", "description"))
        rows.append([np.log1p(frequencies[seller]), np.log1p(len(p["store"])),
                     p["store"].isupper(), p["store"].istitle(), bool(seller and seller in title.casefold()),
                     bool(seller and title.casefold().startswith(seller)),
                     bool(seller and seller in features.casefold()), bool(seller and seller in description.casefold()),
                     len(features)/(1+len(title)), len(description)/(1+len(title)),
                     *field_format(title), *field_format(features), *field_format(description)])
    return np.asarray(rows, dtype=np.float32), stores


def forest_leaf_average(learn, held, split_target, targets, cfg, seed):
    """Predict a distribution by averaging target vectors in supervised forest leaves."""
    params = dict(boosting_type="rf", objective="regression", max_depth=cfg["format_max_depth"],
                  num_leaves=cfg["format_num_leaves"], min_data_in_leaf=cfg["format_min_samples_leaf"],
                  feature_fraction=cfg["format_max_features"], bagging_fraction=cfg["format_bagging_fraction"],
                  bagging_freq=1, seed=seed, num_threads=cfg["threads"], verbosity=-1,
                  deterministic=True, force_col_wise=True)
    forest = lgb.train(params, lgb.Dataset(learn, label=split_target), num_boost_round=cfg["format_trees"])
    fit_leaves = forest.predict(learn, pred_leaf=True, num_threads=cfg["threads"])
    pred_leaves = forest.predict(held, pred_leaf=True, num_threads=cfg["threads"])
    result = np.zeros((len(held), targets.shape[1]))
    for i in range(fit_leaves.shape[1]):
        leaf = fit_leaves[:, i]
        count = np.bincount(leaf)
        values = np.zeros((len(count), targets.shape[1]))
        np.add.at(values, leaf, targets)
        result += (values/count[:, None])[pred_leaves[:, i]]/fit_leaves.shape[1]
    return result


def predict_format(style, stores, year, ids, training_meta, profile_target, adjusted, cfg, profile_cfg):
    """Product-fold out-of-fold residual predictions for date and non-date targets.

    All CDF columns are averages of review-level indicators, hence the distribution
    captures review timing and spread at the same time. Seller mixtures use only
    products in the training folds and shrink toward the catalog-format CDF.
    """
    grid = np.arange(cfg["cdf_year_min"], cfg["cdf_year_max"]+0.5*cfg["cdf_year_step"], cfg["cdf_year_step"])
    date_residual = training_meta[..., 0]-year[ids, None]
    cdf = (date_residual[..., None] <= grid).mean(1)
    target = np.column_stack((np.median(date_residual, axis=1), cdf,
                              profile_target-adjusted[ids]))
    matrix = np.column_stack((style, year)).astype(np.float32)
    n = len(matrix)
    folds = np.random.default_rng(profile_cfg["seed"]).permutation(n) % profile_cfg["profile_folds"]
    result = np.empty((n, target.shape[1]), dtype=np.float64)
    global_cdf = np.empty((n, len(grid)))
    seller_cdf = np.empty_like(global_cdf)
    _, groups = np.unique(stores, return_inverse=True)
    valid_store = np.array([bool(st) for st in stores])
    for fold in range(profile_cfg["profile_folds"]):
        learn, held = folds[ids] != fold, folds == fold
        y = target[learn]
        fit_matrix, held_matrix = matrix[ids[learn]], matrix[held]
        seed = profile_cfg["seed"]+fold
        era_prediction = forest_leaf_average(fit_matrix, held_matrix, y[:, 0], y[:, :len(grid)+1], cfg, seed)
        profile = y[:, len(grid)+1:]
        scale = profile.std(0)
        scale[scale == 0.] = 1.
        normalized = (profile-profile.mean(0))/scale
        _, vectors = np.linalg.eigh(np.cov(normalized.T))
        profile_prediction = forest_leaf_average(fit_matrix, held_matrix, normalized @ vectors[:, -1],
                                                  profile, cfg, seed)
        pred = np.column_stack((era_prediction, profile_prediction))
        result[held] = pred
        global_cdf[held] = cdf[learn].mean(0)
        support = groups[ids[learn]]
        total = np.zeros((groups.max()+1, len(grid)))
        np.add.at(total, support, cdf[learn])
        count = np.bincount(support, minlength=len(total))[groups[held]]
        prior = cfg["seller_cdf_prior_products"]
        own = pred[:, 1:len(grid)+1]
        blended = (total[groups[held]]+prior*own)/(count[:, None]+prior)
        seller_cdf[held] = np.where(valid_store[held, None], blended, own)
    format_cdf = result[:, 1:len(grid)+1]
    for probabilities in (global_cdf, format_cdf, seller_cdf):
        if (np.diff(probabilities, axis=1) < -1e-8).any() or probabilities.min() < -1e-8 or probabilities.max() > 1+1e-8:
            raise ValueError("Predicted review-year CDF is invalid")
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite format prediction")
    return grid, year+result[:, 0], global_cdf, format_cdf, seller_cdf, adjusted+result[:, len(grid)+1:]


def crps(candidates, query_dates, year, cdf, grid):
    """Mean per-review CRPS in years on candidate-relative one-year CDF bins."""
    result = np.empty(candidates.shape)
    step = grid[1]-grid[0]
    for start in range(0, len(candidates), 256):
        sl = slice(start, start+256)
        rows = candidates[sl]
        delta = query_dates[sl, None, :]-year[rows, None]
        empirical = (delta[..., None] <= grid).mean(2)
        probability = cdf[rows]
        area = (probability**2-2*probability*empirical+empirical).sum(2)*step
        outside = (np.maximum(grid[0]-delta, 0.)+np.maximum(delta-grid[-1], 0.)).mean(2)
        result[sl] = area+outside
    return result


def bare_parent(items, linked, scores, observed, correction, new_logits, roots, taxonomy, query_year, year,
                final, locked, redesign, size):
    leaf, weight = final["pairwise_strength"], final["era_weight"]
    _, parents = sweep(items, linked, scores, observed, correction, new_logits, roots, taxonomy.sizes[0],
                       query_year, year, {"00_control": (leaf, weight)}, locked, redesign)
    pre = parents["00_control"][0]
    pairs = earlier_boundary_pairs(items, pre, linked, scores, observed, correction, new_logits,
                                   query_year, year, leaf, weight)
    delta, utility_delta, _ = competition_delta(items, pairs, scores, correction, query_year, year,
                                                leaf, weight, size)
    parent = select_exchanges(pre, replace(pairs, margin=pairs.margin+delta, utility=pairs.utility+utility_delta), 1, 0.)
    base = scores.global_score+leaf*correction-weight*np.abs(query_year[:, None]-year[items])
    np.put_along_axis(base, pairs.order, gather(base, pairs.order)+utility_delta, axis=1)
    return parent, base


def pool_and_gate(items, linked, accepted, base, observed, correction, new_logits, profile_cfg, size):
    pool = reference_pool(items, ~linked, accepted, base, np.arange(size), profile_cfg["profile_depth"])
    cached, adapted = gather(observed, pool.columns), gather(new_logits, pool.columns)
    residual = gather(correction, pool.columns)
    gate = (cached[:, :10, None] & cached[:, None, 10:] & (adapted[:, None, 10:] > adapted[:, :10, None])
            & (residual[:, None, 10:] > 0.))
    return pool, gate


def evidence_arms(pool, items, query_meta, profile_actual, training_actual, adjusted, ids, year, forecasts,
                  final, profile_cfg):
    grid, style_year, global_cdf, format_cdf, seller_cdf, style_profile = forecasts
    rows = gather(items, pool.columns)
    query_year = np.median(query_meta[..., 0], axis=1)
    old_gap = np.abs(query_year[:, None]-year[rows])
    era_weight = final["era_weight"]
    columns = np.arange(1, 7)
    old = profile_scores(pool, items, profile_actual, adjusted, training_actual-adjusted[ids], columns,
                         profile_cfg["profile_degrees_of_freedom"])
    new = profile_scores(pool, items, profile_actual, style_profile, training_actual-style_profile[ids], columns,
                         profile_cfg["profile_degrees_of_freedom"])
    # Convert each replacement's score difference to the old profile evidence units.
    factor = era_weight/profile_cfg["profile_strength"]
    arms = {"format_profile": new-old,
            "format_median": factor*(old_gap-np.abs(query_year[:, None]-style_year[rows]))}
    for key, cdf in (("global_cdf", global_cdf), ("format_cdf", format_cdf), ("seller_cdf", seller_cdf)):
        arms[key] = factor*(old_gap-crps(rows, query_meta[..., 0], year, cdf, grid))
    return old, arms


def selected_metrics(incumbent, variant, items, linked, gold, fit, attached):
    if not (np.array_equal(gather(linked, incumbent), gather(linked, variant)) and
            np.array_equal(incumbent[gather(linked, incumbent)], variant[gather(linked, incumbent)])):
        raise ValueError("A reference slot was changed in the bare experiment")
    return paired_stats(selected_items(items, incumbent), selected_items(items, variant), gold, fit, attached)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/bare_catalog_era.json")
    parser.add_argument("--dev-scores", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    start = perf_counter()
    config = resolve(args.config)
    cfg = read_json(config)
    torch.set_num_threads(cfg["threads"])
    profile_cfg = read_json(resolve(cfg["profile_config"]))
    ref_cfg = read_json(resolve(profile_cfg["reference_config"]))
    final = read_json(resolve(ref_cfg["baseline_config"]))
    ec = read_json(resolve(final["era_config"]))
    redesign = read_json(resolve(read_json(resolve(ec["pairwise_config"]))["redesign_config"]))
    qq = read_json(resolve(redesign["qq_config"]))
    era = read_json(resolve(ec["era_config"]))
    locked = read_json(resolve(final["strength_result_record"]))["frozen_control_leaf_strength"]
    ref_receipt = read_json(resolve(profile_cfg["incumbent_run"])/"summary.json")
    dev_receipt = read_json(resolve(cfg["development_receipt"]))
    test_receipt = read_json(resolve(cfg["test_receipt"]))
    output = run_directory(args.run_id)
    with lock_run(output):
        output.mkdir(parents=True, exist_ok=False)
        report = {"config": cfg, "config_sha256": file_sha256(config), "originals_verified": verify_originals()}
        catalog, train = (load_raw_source(k)[0] for k in ("catalog", "train_gold"))
        index = {p["item_id"]: i for i, p in enumerate(catalog)}
        ids = np.array([index[p["item_id"]] for p in train])
        owners = np.full(len(catalog), -1, dtype=int)
        owners[ids] = np.arange(len(train))
        style, stores = catalog_format(catalog)
        x = item_vectors(catalog, era["era"])
        print("Catalog features:", style.shape, "TF-IDF:", x.shape, flush=True)
        data, items, linked, scores, observed, correction, new_logits, sources = dev_inputs(
            redesign, qq, catalog, train, resolve(args.dev_scores))
        if sources != dev_receipt["sources"]:
            raise ValueError("Development inputs differ from the incumbent")
        taxonomy, truth, predicted, head, _ = category_inputs(data, catalog=catalog, train=train)
        if head != read_json(resolve(ref_cfg["baseline_receipt"]))["category_head_sha256"]:
            raise ValueError("Category head differs")
        roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
        q, gold, fit, attached = (data[k] for k in ("queries", "gold", "fit", "attached"))
        _, _, labels, orders, rows, ref, _ = load_dev(read_json(resolve(qq["replay"])))
        if not (np.array_equal(rows, items) and np.array_equal(labels["queries"], q)
                and np.array_equal(ref, linked) and np.array_equal(orders[q, :3], data["reviews"])):
            raise ValueError("Development review alignment differs")
        meta = metadata(train, orders)
        mask = np.ones(len(train), dtype=bool)
        mask[q] = False
        actual = statistics(meta[:, :3])
        target = np.mean([statistics(meta[:, i, :]) for i in combinations(range(5), 3)], axis=0)
        year = predict_year(x, ids[mask], median_years(train)[mask], era["era"], era["seed"])
        query_year = np.median(meta[q, :3, 0], axis=1)
        parent, base = bare_parent(items, linked, scores, observed, correction, new_logits, roots, taxonomy,
                                   query_year, year, final, locked, redesign, len(catalog))
        model, priors = old_model(ref_receipt["development"]["model"])
        rp = reference_pool(items, linked, parent, scores.global_score+scores.qq_bonus, owners, ref_cfg["depth"])
        accepted = select_reference_exchange(rp, score_edges(rp, meta[q, :3], meta[:, 3:], model, priors, ref_cfg),
                                             ref_cfg["strength"])
        pool, gate = pool_and_gate(items, linked, accepted, base, observed, correction, new_logits, profile_cfg, len(catalog))
        prediction = profile_predictions(x, ids[mask], target[mask], profile_cfg)
        adjusted = prediction+store_residual(catalog, ids[mask], target[mask]-prediction[ids[mask]], profile_cfg["store_shrinkage"])
        old = profile_scores(pool, items, actual[q], adjusted, actual[mask]-adjusted[ids[mask]], np.arange(1, 7),
                             profile_cfg["profile_degrees_of_freedom"])
        control = ce_gated_exchange(pool, old, gate, profile_cfg["profile_strength"])
        replay = selected_metrics(accepted, control, items, linked, gold, fit, attached)
        recorded = dev_receipt["profile"]["nondate_store"]["strict_0.25"]
        if any(replay[k][m] != recorded[k][m] for k in ("fit", "assessment")
               for m in ("hits", "restored", "lost", "changed_queries")):
            raise ValueError("Existing bare profile development did not replay")
        print("Replayed incumbent dev:", replay["fit"]["hits"], replay["assessment"]["hits"], flush=True)
        forecasts = predict_format(style, stores, year, ids[mask], meta[mask], target[mask], adjusted, cfg, profile_cfg)
        grid, style_year, global_cdf, format_cdf, seller_cdf, _ = forecasts
        query_dates = meta[q, :3, 0]
        bare_mask = ~attached
        report["forecast_quality_bare"] = {
            "queries": int(bare_mask.sum()),
            "old_median_mae_years": float(np.abs(query_year-year[gold])[bare_mask].mean()),
            "format_median_mae_years": float(np.abs(query_year-style_year[gold])[bare_mask].mean()),
            "old_point_crps_years": float(np.abs(query_dates-year[gold, None])[bare_mask].mean()),
            **{name+"_crps_years": float(crps(gold[:, None], query_dates, year, cdf, grid)[bare_mask].mean())
               for name, cdf in (("global", global_cdf), ("format", format_cdf), ("seller", seller_cdf))}}
        print("Forecast quality:", report["forecast_quality_bare"], flush=True)
        old_new, arms = evidence_arms(pool, items, meta[q, :3], actual[q], actual[mask], adjusted, ids[mask], year,
                                      forecasts, final, profile_cfg)
        if not np.array_equal(old_new, old):
            raise ValueError("Baseline evidence changed during format ablation")
        report.update(development_control=replay, development_sources=sources, development={})
        chosen = []
        for family, evidence in arms.items():
            options = []
            for strength in cfg["strengths"]:
                variant = ce_gated_exchange(pool, old+strength*evidence, gate, profile_cfg["profile_strength"])
                metrics = selected_metrics(control, variant, items, linked, gold, fit, attached)
                name = f"{family}_{strength:g}"
                report["development"][name] = {"metrics": metrics, "membership": membership(control, variant, linked)}
                fit_gain = metrics["fit"]["restored"]-metrics["fit"]["lost"]
                gain = metrics["assessment"]["restored"]-metrics["assessment"]["lost"]
                options.append((fit_gain, -strength, gain, name))
                print(name, "fit/assessment net:", fit_gain, gain, flush=True)
            fit_gain, negative_strength, gain, name = max(options, key=lambda v: v[:2])
            if fit_gain >= 0 and gain >= 0 and fit_gain+gain > 0:
                chosen.append((family, -negative_strength, name))
        report["chosen"] = chosen
        report["development_elapsed_seconds"] = perf_counter()-start
        save_json(output/"summary.json", report)
        if not chosen:
            return
        del data, items, linked, scores, observed, correction, new_logits, roots, rp, pool, forecasts, arms, old, old_new

        print("Refitting selected catalog profiles on all 20,000 labeled products.", flush=True)
        test = load_raw_source("test_queries")[0]
        items, linked, scores, observed, correction, new_logits, queries, products, _, sources = test_inputs(
            redesign, qq, catalog, train, test, resolve(final["score_return"]), read_json(resolve(redesign["leaf_receipt"])))
        if sources != test_receipt["test_sources"]:
            raise ValueError("Test score sources differ")
        roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
        test_orders = np.stack([np.random.default_rng([profile_cfg["seed"], 3, i]).permutation(5) for i in range(len(test))])
        test_meta = metadata(test, test_orders)
        year = predict_year(x, ids, median_years(train), era["era"], era["seed"])
        query_year = median_years(test)
        parent, base = bare_parent(items, linked, scores, observed, correction, new_logits, roots, taxonomy,
                                   query_year, year, final, locked, redesign, len(catalog))
        def read(path, digest):
            return candidate_columns(items, read_ranking(resolve(path), digest, queries, products, index))
        archived_parent = read(ref_cfg["baseline_csv"], ref_cfg["baseline_sha256"])
        if not np.array_equal(parent, archived_parent):
            raise ValueError("Prior bare parent did not replay")
        accepted = read(resolve(profile_cfg["incumbent_run"])/"submission.csv", profile_cfg["incumbent_sha256"])
        incumbent = read(cfg["incumbent_csv"], cfg["incumbent_sha256"])
        pool, gate = pool_and_gate(items, linked, accepted, base, observed, correction, new_logits, profile_cfg, len(catalog))
        target = statistics(meta)
        prediction = profile_predictions(x, ids, target, profile_cfg)
        adjusted = prediction+store_residual(catalog, ids, target-prediction[ids], profile_cfg["store_shrinkage"])
        forecasts = predict_format(style, stores, year, ids, meta, target, adjusted, cfg, profile_cfg)
        old, arms = evidence_arms(pool, items, test_meta, statistics(test_meta), target, adjusted, ids, year,
                                  forecasts, final, profile_cfg)
        if not np.array_equal(ce_gated_exchange(pool, old, gate, profile_cfg["profile_strength"]), incumbent):
            raise ValueError("The public 0.87239 bare profile did not replay")
        report["exports"] = {}
        for family, strength, name in chosen:
            variant = ce_gated_exchange(pool, old+strength*arms[family], gate, profile_cfg["profile_strength"])
            if not (np.array_equal(gather(linked, incumbent), gather(linked, variant)) and
                    np.array_equal(incumbent[gather(linked, incumbent)], variant[gather(linked, incumbent)])):
                raise ValueError("A reference slot changed")
            changes = membership(incumbent, variant, linked)
            path = output/(name+".csv")
            validation = write_submission(path, queries, products, selected_items(items, variant))
            report["exports"][name] = {"file": path.name, "sha256": file_sha256(path), "membership": changes,
                                       "validation": validation}
            print(name, "test changed sets:", changes["changed_sets"], flush=True)
        report["test_sources"] = sources
        report["elapsed_seconds"] = perf_counter()-start
        save_json(output/"summary.json", report)


if __name__ == "__main__":
    main()
