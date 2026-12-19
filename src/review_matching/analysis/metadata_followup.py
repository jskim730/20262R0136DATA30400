"""Two separately controlled candidates around the user-reported 0.87219 result."""

import argparse
from dataclasses import replace

import numpy as np
from scipy.sparse.linalg import lsqr
import torch

from .category_minority_dev import category_inputs, prefix
from .postprocess_latest_strengths import sweep
from .postprocess_redesign import gather, membership, selected_items, test_inputs
from .qq_metadata import metadata
from .qq_positive_formula_export import read_ranking
from .qq_transfer import item_vectors, predict_year
from ..common.io import check_hashes, file_sha256, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..postprocess.bare_selection import earlier_boundary_pairs, competition_delta, select_exchanges
from ..postprocess.overlap_evidence import median_years
from ..postprocess.reference_metadata import (FEATURE_NAMES, check_exchange, reference_pool, score_edges,
                                               select_reference_exchange)
from ..reranker.overlap_split import review_orders


def statistics(bag):
    """Review-set summary (time spread, votes, rating, purchase status, length)."""
    return np.column_stack((np.log1p(np.ptp(bag[..., 0], axis=1)), bag[..., 1].mean(1),
                            bag[..., 2].mean(1), bag[..., 3].mean(1), bag[..., 4].mean(1),
                            bag[..., 2].std(1), (bag[..., 1] == 0).mean(1)))


def profile_predictions(x, ids, target, cfg):
    """Predict each catalog product using labeled products in different folds."""
    folds = np.random.default_rng(cfg["seed"]).permutation(x.shape[0]) % cfg["profile_folds"]
    result = np.empty((x.shape[0], target.shape[1]))
    for fold in range(cfg["profile_folds"]):
        use, predict = folds[ids] != fold, folds == fold
        learn, values = x[ids[use]], target[use]
        means = values.mean(0)
        for column in range(target.shape[1]):
            w, status, *_ = lsqr(learn, values[:, column]-means[column], damp=np.sqrt(cfg["profile_ridge"]),
                                 atol=cfg["profile_solver_tolerance"], btol=cfg["profile_solver_tolerance"])
            if status not in (0, 1, 2):
                raise ValueError("Profile ridge did not converge")
            result[predict, column] = means[column]+x[predict]@w
    return result


def store_residual(catalog, ids, residual, shrinkage):
    """Seller-level residual estimate, excluding a product's own review statistics."""
    stores = [p["store"].strip().casefold() for p in catalog]
    _, groups = np.unique(stores, return_inverse=True)
    group = groups[ids]
    total = np.zeros((groups.max()+1, residual.shape[1]))
    np.add.at(total, group, residual)
    count = np.bincount(group, minlength=len(total))
    amount, support = total[groups], count[groups]
    amount[ids] -= residual
    support[ids] -= 1
    adjustment = amount/(support[:, None]+shrinkage)
    adjustment[np.array([not s for s in stores])] = 0.
    return adjustment


def profile_scores(pool, items, observed, predicted, residual, columns, degrees):
    """Multivariate Student-t log density using empirical held-out residual covariance."""
    covariance = np.atleast_2d(np.cov(residual[:, columns].T))
    if np.linalg.eigvalsh(covariance).min() <= 0.:
        raise ValueError("Profile residual covariance is singular")
    precision = np.linalg.inv(covariance)
    candidates = gather(items, pool.columns)
    difference = observed[:, None, columns]-predicted[candidates][:, :, columns]
    distance = np.einsum("...i,ij,...j->...", difference, precision, difference)
    return -(degrees+len(columns))*.5*np.log1p(distance/degrees)


def ce_gated_exchange(pool, evidence, gate, strength):
    """Require both endpoints to have CE scores, CE agreement, and positive residual."""
    visible = pool.owners >= 0
    allowed = visible[:, :10, None] & visible[:, None, 10:] & gate
    margins = np.where(allowed, strength*(evidence[:, None, 10:]-evidence[:, :10, None])-pool.gap, -np.inf)
    flat = margins.reshape(len(evidence), -1)
    best, q = flat.argmax(1), np.arange(len(evidence))
    slot, challenger = np.divmod(best, margins.shape[-1])
    active = flat[q, best] > 0.
    result = pool.columns[:, :10].copy()
    result[q[active], slot[active]] = pool.columns[q[active], 10+challenger[active]]
    return result


def candidate_columns(items, ranked):
    result = np.empty_like(ranked)
    for start in range(0, len(items), 512):
        sl = slice(start, start+512)
        match = items[sl, :, None] == ranked[sl, None, :]
        if not np.all(match.sum(1) == 1):
            raise ValueError("Ranking does not map uniquely to the archived Top-500")
        result[sl] = match.argmax(1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/metadata_followup_087219.json")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    path = resolve(args.config)
    cfg = read_json(path)
    ref_cfg = read_json(resolve(cfg["reference_config"]))
    final = read_json(resolve(ref_cfg["baseline_config"]))
    ec = read_json(resolve(final["era_config"]))
    redesign = read_json(resolve(read_json(resolve(ec["pairwise_config"]))["redesign_config"]))
    qq = read_json(resolve(redesign["qq_config"]))
    era = read_json(resolve(ec["era_config"]))
    locked = read_json(resolve(final["strength_result_record"]))["frozen_control_leaf_strength"]
    receipt = read_json(resolve(cfg["incumbent_run"])/"summary.json")
    if (receipt["test"]["submission_sha256"] != cfg["incumbent_sha256"]
            or receipt["public_kaggle_result"]["score"] != 0.87219
            or receipt["config_sha256"] != file_sha256(resolve(cfg["reference_config"]))):
        raise ValueError("Incumbent receipt differs from the verified public submission")
    output = run_directory(args.run_id)
    with lock_run(output):
        if output.exists():
            raise FileExistsError(output)
        originals = verify_originals()
        catalog, train, test = (load_raw_source(k)[0] for k in ("catalog", "train_gold", "test_queries"))
        items, linked, scores, observed, correction, new_logits, queries, products, sizes, sources = test_inputs(
            redesign, qq, catalog, train, test, resolve(final["score_return"]),
            read_json(resolve(redesign["leaf_receipt"])))
        if sources != receipt["test"]["test_sources"]:
            raise ValueError("Candidate score sources differ from the incumbent")
        index = {p: i for i, p in enumerate(products)}
        ids = np.array([index[p["item_id"]] for p in train])
        owners = np.full(len(catalog), -1, dtype=int)
        owners[ids] = np.arange(len(train))
        original = read_ranking(resolve(cfg["incumbent_run"])/"submission.csv", cfg["incumbent_sha256"],
                                queries, products, index)
        accepted = candidate_columns(items, original)
        parent_rank = read_ranking(resolve(ref_cfg["baseline_csv"]), ref_cfg["baseline_sha256"], queries, products, index)
        parent = candidate_columns(items, parent_rank)
        meta = metadata(train, review_orders(len(train), cfg["seed"]))
        test_orders = np.stack([np.random.default_rng([cfg["seed"], 3, i]).permutation(5) for i in range(len(test))])
        test_meta = metadata(test, test_orders)
        model = receipt["test"]["model"]
        weights = np.array([model["weights"][name] for name in FEATURE_NAMES])
        priors = [{int(k): v for k, v in model[name].items()} for name in ("rating_prior", "verified_prior")]
        strength = receipt["test"]["effective_strength"]
        base = scores.global_score+scores.qq_bonus
        control_pool = reference_pool(items, linked, parent, base, owners, ref_cfg["depth"])
        control = select_reference_exchange(control_pool, score_edges(control_pool, test_meta, meta, weights, priors, ref_cfg), strength)
        if not np.array_equal(control, accepted):
            raise ValueError("The calibrated 5:5 metadata ranking does not reproduce the incumbent")
        wide_pool = reference_pool(items, linked, parent, base, owners, cfg["reference_depth"])
        wide = select_reference_exchange(wide_pool, score_edges(wide_pool, test_meta, meta, weights, priors, ref_cfg), strength)
        # Both variants use the accepted parent, so neither compounds the other.
        check_exchange(items, linked, parent, wide)
        if not np.array_equal(wide[~gather(linked, accepted)], accepted[~gather(linked, accepted)]):
            raise ValueError("Depth change altered a bare slot")
        print("Replayed the 0.87219 reference exchange; fitting 5-review catalog profiles.", flush=True)

        packet = resolve(redesign["dev_run"])/"packet"
        check_hashes(packet, {"evaluate.npz": read_json(packet/"plan.json")["hashes"]["evaluate.npz"]})
        with np.load(packet/"evaluate.npz", allow_pickle=False) as data:
            taxonomy, truth, predicted, head_hash, _ = category_inputs(data, catalog=catalog, train=train)
        if head_hash != read_json(resolve(ref_cfg["baseline_receipt"]))["category_head_sha256"]:
            raise ValueError("Profile replay uses a different category head")
        roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
        x = item_vectors(catalog, era["era"])
        p_year = predict_year(x, ids, median_years(train), era["era"], era["seed"])
        q_year = median_years(test)
        leaf, era_weight = final["pairwise_strength"], final["era_weight"]
        _, parents = sweep(items, linked, scores, observed, correction, new_logits, roots, taxonomy.sizes[0],
                           q_year, p_year, {"00_control": (leaf, era_weight)}, locked, redesign)
        pre_bare = parents["00_control"][0]
        pairs = earlier_boundary_pairs(items, pre_bare, linked, scores, observed, correction, new_logits,
                                       q_year, p_year, leaf, era_weight)
        delta, utility_delta, _ = competition_delta(items, pairs, scores, correction, q_year, p_year,
                                                    leaf, era_weight, len(catalog))
        replay = select_exchanges(pre_bare, replace(pairs, margin=pairs.margin+delta, utility=pairs.utility+utility_delta), 1, 0.)
        if not np.array_equal(replay, parent):
            raise ValueError("Bare parent differs from the prior verified ranking")
        bare_base = scores.global_score+leaf*correction-era_weight*np.abs(q_year[:, None]-p_year[items])
        np.put_along_axis(bare_base, pairs.order, gather(bare_base, pairs.order)+utility_delta, axis=1)
        bare = reference_pool(items, ~linked, accepted, bare_base, np.arange(len(catalog)), cfg["profile_depth"])
        cached, adapted = gather(observed, bare.columns), gather(new_logits, bare.columns)
        residual_ce = gather(correction, bare.columns)
        gate = (cached[:, :10, None] & cached[:, None, 10:]
                & (adapted[:, None, 10:] > adapted[:, :10, None]) & (residual_ce[:, None, 10:] > 0.))
        target = statistics(meta)
        prediction = profile_predictions(x, ids, target, cfg)
        adjusted = prediction+store_residual(catalog, ids, target-prediction[ids], cfg["store_shrinkage"])
        # Full five-review targets and their held-out residual covariance match the test bag size.
        evidence = profile_scores(bare, items, statistics(test_meta), adjusted, target-adjusted[ids],
                                  np.arange(1, 7), cfg["profile_degrees_of_freedom"])
        profile = ce_gated_exchange(bare, evidence, gate, cfg["profile_strength"])
        check_exchange(items, ~linked, accepted, profile)
        if not np.array_equal(ce_gated_exchange(bare, evidence, gate, 0.), accepted):
            raise ValueError("Zero-strength profile does not reproduce the incumbent")

        output.mkdir(parents=True, exist_ok=False)
        report = {"config": cfg, "originals_verified": originals, "baseline_sha256": cfg["incumbent_sha256"],
                  "test_sources": sources, "exports": {}}
        for name, columns in (("reference_depth100", wide), ("bare_profile_ce_confirmed", profile)):
            ranked = selected_items(items, columns)
            changes = membership(accepted, columns, linked)
            if not np.array_equal(gather(linked, accepted), gather(linked, columns)):
                raise ValueError("A candidate changed the number or position of reference slots")
            csv_path = output/(name+".csv")
            validation = write_submission(csv_path, queries, products, ranked)
            report["exports"][name] = {"file": csv_path.name, "membership": changes,
                                       "validation": validation, "sha256": file_sha256(csv_path)}
            print(name, changes["changed_sets"], "changed queries", flush=True)
        save_json(output/"summary.json", report)


if __name__ == "__main__":
    main()
