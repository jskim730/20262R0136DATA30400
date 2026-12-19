"""Reference-only incremental distribution matching on the archived ranking.

Train conditional likelihood residuals after the existing non-date metadata and
median-date evidence. The two arms add temporal features, then joint per-review
temporal/behavioral evidence. No encoder is trained or scored here.
"""
import argparse
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
import torch

from .category_minority_dev import category_inputs, paired_stats, prefix
from .metadata_followup import candidate_columns
from .postprocess_redesign import dev_inputs, gather, membership, selected_items, test_inputs
from .qq_metadata import metadata, same_leaf_pairs
from .qq_positive_formula_export import read_ranking
from .r2_qq_errors import load_dev
from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory
from ..common.submission import write_submission
from ..data.loading import load_raw_source
from ..postprocess.column_norm import column_penalty
from ..postprocess.redesign import decide, qq_proposal, root_proposal, same_leaf_proposal
from ..postprocess.reference_metadata import (FEATURE_NAMES, calibrate_full_bags, features, reference_pool,
                                               score_edges, select_reference_exchange)
from ..reranker.overlap_split import review_orders


DATE_NAMES = ("date_kde_short", "date_kde_medium", "date_kde_long", "nearest_date_symmetric",
              "first_date_gap", "last_date_gap", "log_span_gap", "date_energy")
JOINT_NAMES = ("joint_date_behavior", "date_conditioned_votes", "date_conditioned_rating",
               "date_conditioned_verified", "date_conditioned_length")


def residual_features(a, b, cfg):
    """Two disjoint review bags [P,Q,5], [P,R,5] -> [P,13]."""
    dates_a, dates_b = a[..., 0], b[..., 0]
    gap = np.abs(a[:, :, None, :] - b[:, None, :, :])
    dates = gap[..., 0]
    date = [(logsumexp(-dates / bw, axis=2) - np.log(b.shape[1])).mean(1)
            for bw in cfg["date_bandwidths_years"]]
    date.extend((-.5*(dates.min(1).mean(1)+dates.min(2).mean(1)),
                 -np.abs(dates_a.min(1)-dates_b.min(1)),
                 -np.abs(dates_a.max(1)-dates_b.max(1)),
                 -np.abs(np.log1p(np.ptp(dates_a, axis=1))-np.log1p(np.ptp(dates_b, axis=1))),
                 -(2*dates.mean((1, 2))
                   -np.abs(dates_a[:, :, None]-dates_a[:, None, :]).mean((1, 2))
                   -np.abs(dates_b[:, :, None]-dates_b[:, None, :]).mean((1, 2)))))
    scaled = gap / np.asarray(cfg["joint_bandwidths"])
    time = -scaled[..., 0]
    normalizer = logsumexp(time, axis=2)
    # Conditional behavior likelihood at dates compatible with each query review.
    combined = [logsumexp(time-scaled[..., 1:].mean(3), axis=2).mean(1)-normalizer.mean(1)]
    combined.extend((logsumexp(time-scaled[..., j], axis=2)-normalizer).mean(1) for j in range(1, 5))
    return np.column_stack(date+combined)


def median_tail(a, b, bank):
    """Existing median-date rank evidence, using a sorted training reference bank."""
    q = np.median(a[..., 0], axis=1)
    r = np.median(b[..., 0], axis=1)
    gap = np.abs(q-r)
    lo = np.minimum(q-gap, r)
    hi = np.maximum(q+gap, r)
    count = np.searchsorted(bank, hi, side="right")-np.searchsorted(bank, lo, side="left")
    return -np.log10(np.maximum(count, 1)/len(bank))


def old_model(record):
    return (np.array([record["weights"][name] for name in FEATURE_NAMES]),
            [{int(k): v for k, v in record[name].items()} for name in ("rating_prior", "verified_prior")])


def fit_residuals(meta, rows, paths, weights, priors, ref_cfg, cfg, date_offset):
    """Train with the accepted metadata and median date as a fixed logit offset."""
    rng = np.random.default_rng(ref_cfg["seed"])
    group_size = ref_cfg["negative_count"]+1
    inputs, offsets = [], []
    for rotation in range(cfg["train_rotations"]):
        left, right = same_leaf_pairs(rows, paths, rng, ref_cfg["negative_count"])
        ordered = np.roll(meta, rotation, axis=1)
        for count in (3, 2):
            a, b = ordered[left, :count], ordered[right, count:]
            bank = np.sort(np.median(ordered[rows, count:, 0], axis=1))
            x = residual_features(a, b, cfg)
            offset = features(a, b, priors, ref_cfg) @ weights + date_offset*median_tail(a, b, bank)
            inputs.append(x.reshape(group_size, len(rows), -1).transpose(1, 0, 2))
            offsets.append(offset.reshape(group_size, len(rows)).T)
    x = np.concatenate(inputs)
    base = np.concatenate(offsets)
    x -= x.mean(1, keepdims=True)
    base -= base.mean(1, keepdims=True)
    scale = np.sqrt(np.mean(x*x, axis=(0, 1)))
    if (scale <= 0).any() or not np.isfinite(scale).all():
        raise ValueError("Degenerate metadata residual feature")
    x /= scale
    models = {}
    for name, width in (("date", len(DATE_NAMES)), ("joint", x.shape[2])):
        values = x[:, :, :width].copy()
        ridge = cfg["ridge"]

        def objective(w):
            logits = base + values @ w
            p = softmax(logits, axis=1)
            loss = (logsumexp(logits, axis=1)-logits[:, 0]).mean()+ridge*(w @ w)
            grad = (np.einsum("ij,ijk->k", p, values)/len(values)-values[:, 0].mean(0)+2*ridge*w)
            return loss, grad

        result = minimize(objective, np.zeros(width), jac=True, method="L-BFGS-B")
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError("Incremental likelihood did not converge")
        models[name] = np.pad(result.x/scale[:width], (0, x.shape[2]-width))
    return models


def residual_edges(pool, query, bank, models, cfg, chunk, *, ref_cfg=None, priors=None):
    qs, cols = np.where(pool.owners >= 0)
    owners = pool.owners[qs, cols]
    output = {k: np.zeros(pool.owners.shape) for k in models}
    only_four = ref_cfg is not None and all(not np.any(w[len(FEATURE_NAMES):]) for w in models.values())
    for start in range(0, len(qs), chunk):
        s = slice(start, start+chunk)
        a, b = query[qs[s]], bank[owners[s]]
        if only_four:
            x = features(a, b, priors, ref_cfg)
        else:
            x = residual_features(a, b, cfg)
            if ref_cfg is not None:
                x = np.column_stack((features(a, b, priors, ref_cfg), x))
        for name, weights in models.items():
            output[name][qs[s], cols[s]] = x @ weights[:x.shape[1]]
    return output


def natural_residuals(pool, query, bank, truth, train_mask, base, priors, ref_cfg, cfg):
    """Fit calibration only on naturally retrieved reference products in the fit split."""
    valid = pool.owners >= 0
    groups = train_mask & truth.any(1) & (valid.sum(1) >= 2)
    valid, truth, base = valid[groups], truth[groups], base[groups]
    if not np.array_equal(truth.sum(1), np.ones(len(truth))):
        raise ValueError("Natural calibration needs exactly one visible answer per group")
    rows, cols = np.where(valid)
    a, b = query[groups][rows], bank[pool.owners[groups][rows, cols]]
    values = np.column_stack((features(a, b, priors, ref_cfg), residual_features(a, b, cfg)))
    x = np.zeros((*valid.shape, values.shape[-1]))
    x[rows, cols] = values
    x -= np.sum(x, axis=1, keepdims=True)/valid.sum(1)[:, None, None]
    x *= valid[..., None]
    scale = np.sqrt(np.sum(x*x, axis=(0, 1))/valid.sum())
    if (scale <= 0).any():
        raise ValueError("Degenerate naturally retrieved feature")
    x /= scale
    base = np.where(valid, base, -np.inf)
    models = {}
    for name, width in (("natural_four", len(FEATURE_NAMES)), ("natural_joint", x.shape[2])):
        f = x[:, :, :width].copy()
        gold_features = f[truth]
        gold_base = base[truth]

        def loss(w):
            logits = base+f @ w
            p = softmax(logits, axis=1)
            ridge = cfg["natural_ridge"]
            nll = (logsumexp(logits, axis=1)-gold_base-gold_features @ w).mean()+ridge*(w @ w)
            gradient = (np.einsum("ij,ijk->k", p, f)/len(f)-gold_features.mean(0)+2*ridge*w)
            return nll, gradient

        result = minimize(loss, np.zeros(width), jac=True, method="L-BFGS-B")
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError("Natural candidate calibration failed")
        # Express the residual in units of the previous reference matcher.
        models[name] = np.pad(result.x/scale[:width]/ref_cfg["strength"], (0, x.shape[2]-width))
    print("Natural fit groups:", int(groups.sum()), "reference pairs:", int(valid.sum()), flush=True)
    return models, int(groups.sum())


def replace_references(parent, variant, incumbent, linked):
    """Carry alternative reference membership into the newest bare decisions."""
    mask = gather(linked, parent)
    if not (np.array_equal(mask, gather(linked, incumbent)) and
            np.array_equal(mask, gather(linked, variant))):
        raise ValueError("Reference slot composition differs")
    result = incumbent.copy()
    result[mask] = variant[mask]
    return result


def reference_competition(items, scores, pool, evidence, strength, size):
    """Recompute leave-one-out mass after centered reference metadata evidence."""
    visible = pool.owners >= 0
    count = visible.sum(1)
    mean = np.divide(np.where(visible, evidence, 0.).sum(1), count,
                     out=np.zeros(len(count)), where=count > 0)
    row, col = np.where(visible)
    updated = scores.local_score.copy()
    updated[row, pool.columns[row, col]] += strength*(evidence[row, col]-mean[row])
    _, old, _ = column_penalty(items, scores.local_score, size, 1.)
    if not np.array_equal(scores.local_score-scores.column_strength*old, scores.global_score):
        raise ValueError("Archived column penalty failed replay")
    _, new, _ = column_penalty(items, updated, size, 1.)
    return np.where(visible, -scores.column_strength*gather(new-old, pool.columns)/strength, 0.)


def export_candidates(cfg, ref_cfg, receipt, final, redesign, qq, catalog, train, products, index, owners,
                      meta, models, chosen, natural, output, report, start, *, competition=False):
    print("Loading test scores for selected residuals.", flush=True)
    model, priors = old_model(receipt["test"]["model"])
    models = {k: models[k] for k, _, _ in chosen} if not competition else {}
    edge_options = {"ref_cfg": ref_cfg, "priors": priors} if natural else {}
    test = load_raw_source("test_queries")[0]
    items, linked, scores, _, _, _, queries, product_ids, _, sources = test_inputs(
        redesign, qq, catalog, train, test, resolve(final["score_return"]), read_json(resolve(redesign["leaf_receipt"])))
    if sources != receipt["test"]["test_sources"] or product_ids != products:
        raise ValueError("Test score sources differ")
    read = lambda path, digest: candidate_columns(items, read_ranking(resolve(path), digest, queries, products, index))
    parent = read(ref_cfg["baseline_csv"], ref_cfg["baseline_sha256"])
    incumbent = read(cfg["incumbent_csv"], cfg["incumbent_sha256"])
    pool = reference_pool(items, linked, parent, scores.global_score+scores.qq_bonus, owners, ref_cfg["depth"])
    query_orders = np.stack([np.random.default_rng([ref_cfg["seed"], 3, i]).permutation(5) for i in range(len(test))])
    test_meta = metadata(test, query_orders)
    old = score_edges(pool, test_meta, meta, model, priors, ref_cfg)
    old_strength = receipt["test"]["effective_strength"]
    control = select_reference_exchange(pool, old, old_strength)
    if not np.array_equal(replace_references(parent, control, incumbent, linked), incumbent):
        raise ValueError("The 0.87239 reference slots did not replay")
    if competition:
        full = {"competition": reference_competition(items, scores, pool, old, old_strength, len(catalog))}
    else:
        full = residual_edges(pool, test_meta, meta, models, cfg, ref_cfg["chunk_pairs"], **edge_options)
        rotated = {k: np.zeros_like(v) for k, v in full.items()}
        for rotation in range(ref_cfg["calibration_rotations"]):
            part = residual_edges(pool, np.roll(test_meta, rotation, axis=1)[:, :3],
                                  np.roll(meta, rotation, axis=1)[:, 3:], models, cfg, ref_cfg["chunk_pairs"],
                                  **edge_options)
            for k in part:
                rotated[k] += part[k]/ref_cfg["calibration_rotations"]
    report["exports"] = {}
    for family, strength, name in chosen:
        if competition:
            cal = {"method": "recomputed directly at 5:5"}
            combined = old+strength*full[family]
        else:
            cal = calibrate_full_bags(full[family], rotated[family], pool.owners >= 0)
            if cal["contrast_correlation"] < cfg["minimum_calibration_correlation"]:
                report["exports"][name] = {"calibration": cal, "skipped": "Poor 5:5 to 3:2 transfer"}
                continue
            combined = old+strength*cal["scale"]*ref_cfg["strength"]/old_strength*full[family]
        variant = select_reference_exchange(pool, combined, old_strength)
        result = replace_references(parent, variant, incumbent, linked)
        if not np.array_equal(result[~gather(linked, incumbent)], incumbent[~gather(linked, incumbent)]):
            raise ValueError("A bare slot changed")
        path = output/(name+".csv")
        validation = write_submission(path, queries, products, selected_items(items, result))
        changes = membership(incumbent, result, linked)
        report["exports"][name] = {"file": path.name, "sha256": file_sha256(path), "calibration": cal,
                                   "membership": changes, "validation": validation}
        print(name, "changed sets:", changes["changed_sets"], flush=True)
    report["test_sources"] = sources
    report["elapsed_seconds"] = perf_counter()-start
    save_json(output/"summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/reference_metadata_residual.json")
    parser.add_argument("--dev-scores")
    parser.add_argument("--diagnostic-from", help="Export one tied-fit, assessment-positive natural arm from a saved run")
    parser.add_argument("--run-id", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--natural", action="store_true", help="Fit on actual retrieved fit reference candidates")
    mode.add_argument("--competition", action="store_true", help="Recompute reference competition instead of fitting a residual")
    args = parser.parse_args()
    if (args.diagnostic_from and not args.natural) or (not args.diagnostic_from and not args.dev_scores):
        parser.error("Provide --dev-scores for development or --natural --diagnostic-from for the diagnostic")
    torch.set_num_threads(4)
    start = perf_counter()
    config = resolve(args.config)
    cfg = read_json(config)
    ref_cfg = read_json(resolve(cfg["reference_config"]))
    receipt = read_json(resolve(cfg["reference_receipt"]))
    final = read_json(resolve(ref_cfg["baseline_config"]))
    ec = read_json(resolve(final["era_config"]))
    redesign = read_json(resolve(read_json(resolve(ec["pairwise_config"]))["redesign_config"]))
    qq = read_json(resolve(redesign["qq_config"]))
    frozen = read_json(resolve(final["strength_result_record"]))["frozen_control_leaf_strength"]
    output = run_directory(args.run_id)
    with lock_run(output):
        output.mkdir(parents=True, exist_ok=False)
        report = {"config": cfg, "config_sha256": file_sha256(config), "originals_verified": verify_originals()}
        catalog, train = (load_raw_source(k)[0] for k in ("catalog", "train_gold"))
        products = [p["item_id"] for p in catalog]
        index = {p: i for i, p in enumerate(products)}
        owners = np.full(len(catalog), -1, dtype=np.int32)
        owners[[index[p["item_id"]] for p in train]] = np.arange(len(train))
        paths = [p["category_path"] for p in train]
        if args.diagnostic_from:
            previous = resolve(args.diagnostic_from)/"summary.json"
            prior = read_json(previous)
            if (prior["config_sha256"] != report["config_sha256"] or
                    prior["development_sources"] != receipt["development"]["sources"]):
                raise ValueError("Diagnostic receipt differs from this config or score source")
            # Preserve the original development decision. This is a single exploratory
            # candidate, selected at the smallest tied-fit strength with an assessment gain.
            family = "natural_four"
            strength = min(cfg["strengths"])
            name = f"{family}_{strength:g}"
            metrics = prior["development"][name]["metrics"]
            if (metrics["fit"]["restored"] != metrics["fit"]["lost"] or
                    metrics["assessment"]["restored"] <= metrics["assessment"]["lost"]):
                raise ValueError("The preselected weak diagnostic did not meet its screen")
            models = {family: np.array([prior["dev_weights"][family][f]
                                        for f in FEATURE_NAMES+DATE_NAMES+JOINT_NAMES])}
            chosen = [(family, strength, name)]
            report.update(diagnostic_source_sha256=file_sha256(previous), diagnostic_source=str(previous),
                          diagnostic_metrics=metrics, chosen=chosen, exploratory=True)
            meta = metadata(train, review_orders(len(train), ref_cfg["seed"]))
            export_candidates(cfg, ref_cfg, receipt, final, redesign, qq, catalog, train, products, index,
                              owners, meta, models, chosen, True, output, report, start)
            return
        data, items, linked, scores, observed, correction, new_logits, sources = dev_inputs(
            redesign, qq, catalog, train, resolve(args.dev_scores))
        if sources != receipt["development"]["sources"]:
            raise ValueError("Development score sources differ")
        taxonomy, truth, predicted, head, _ = category_inputs(data, catalog=catalog, train=train)
        if head != read_json(resolve(ref_cfg["baseline_receipt"]))["category_head_sha256"]:
            raise ValueError("Category head differs")
        roots = prefix(np.where(linked, truth[items], predicted[items]), taxonomy, 1)
        state = scores.core
        leaf = same_leaf_proposal(state, scores.global_score, linked, observed, correction, new_logits,
                                  frozen, pairwise=True)
        root = root_proposal(state, roots, taxonomy.sizes[0], redesign["root_vote_share"], redesign["root_first_slot"])
        parent, _ = decide(state, leaf, root, qq_proposal(state, scores.global_score, scores.qq_bonus, linked))
        # The later era, competition, and profile decisions are all bare-only. The
        # archived reference exchange counts verify the reference slots of this proxy.
        q, gold, fit, attached = (data[k] for k in ("queries", "gold", "fit", "attached"))
        _, _, labels, orders, cache_items, cache_linked, _ = load_dev(read_json(resolve(qq["replay"])))
        if not (np.array_equal(items, cache_items) and np.array_equal(linked, cache_linked)
                and np.array_equal(labels["queries"], q) and np.array_equal(orders[q, :3], data["reviews"])):
            raise ValueError("Development review alignment differs")
        meta = metadata(train, orders)
        rows = np.setdiff1d(np.arange(len(train)), q)
        model, priors = old_model(receipt["development"]["model"])
        pool = reference_pool(items, linked, parent, scores.global_score+scores.qq_bonus, owners, ref_cfg["depth"])
        old = score_edges(pool, meta[q, :3], meta[:, 3:], model, priors, ref_cfg)
        control = select_reference_exchange(pool, old, ref_cfg["strength"])
        old_stats = paired_stats(selected_items(items, parent), selected_items(items, control), gold, fit, attached)
        for name in ("fit", "assessment"):
            reference = receipt["development"]["result"][name]
            if any(old_stats[name][k] != reference[k] for k in ("restored", "lost", "replaced_slots")):
                raise ValueError("Reference-only development replay differs from previous result")
        # Median-date contribution in the archived QQ fusion is ~0.29 per tail
        # unit. The conditional matcher uses 0.5 ranking strength, hence the offset.
        plan = read_json(resolve(read_json(resolve(qq["replay"]))["development"])/"packet/plan.json")
        mean, scale, coef = map(np.asarray, plan["qq_fusion"]["fusion"])
        date_offset = float(coef[4]/scale[4]/plan["qq_fusion"]["temperature"]/ref_cfg["strength"])
        print("Replayed reference exchanges (fit/assessment):", old_stats["fit"]["replaced_slots"],
              old_stats["assessment"]["replaced_slots"], flush=True)
        if args.competition:
            models = {}
            evidence = {"competition": reference_competition(items, scores, pool, old, ref_cfg["strength"], len(catalog))}
        elif args.natural:
            truth = (gather(items, pool.columns) == gold[:, None]) & (pool.owners >= 0)
            base = gather(scores.global_score+scores.qq_bonus, pool.columns)+ref_cfg["strength"]*old
            models, natural_groups = natural_residuals(pool, meta[q, :3], meta[:, 3:], truth,
                                                       fit & attached, base, priors, ref_cfg, cfg)
            report["natural_fit_groups"] = natural_groups
        else:
            models = fit_residuals(meta, rows, paths, model, priors, ref_cfg, cfg, date_offset)
        feature_names = FEATURE_NAMES+DATE_NAMES+JOINT_NAMES if args.natural else DATE_NAMES+JOINT_NAMES
        edge_options = {"ref_cfg": ref_cfg, "priors": priors} if args.natural else {}
        if not args.competition:
            evidence = residual_edges(pool, meta[q, :3], meta[:, 3:], models, cfg,
                                      ref_cfg["chunk_pairs"], **edge_options)
        report.update(development_control=old_stats, date_offset=date_offset, development={}, development_sources=sources)
        base_rank = selected_items(items, control)
        chosen = []
        for family, value in evidence.items():
            candidates = []
            for strength in cfg["strengths"]:
                variant = select_reference_exchange(pool, old+strength*value, ref_cfg["strength"])
                metrics = paired_stats(base_rank, selected_items(items, variant), gold, fit, attached)
                if any(metrics[k][m] for k in ("fit", "assessment") for m in ("restored_without_ref", "lost_without_ref")):
                    raise ValueError("Reference experiment changed bare-gold correctness")
                name = f"{family}_{strength:g}"
                report["development"][name] = {"metrics": metrics, "membership": membership(control, variant, linked)}
                candidates.append((metrics["fit"]["hits"], -strength, name, metrics))
                print(name, [(metrics[k]["restored"], metrics[k]["lost"]) for k in ("fit", "assessment")], flush=True)
            # Fit chooses a single strength. Assessment is a reuse-aware screen.
            _, neg_strength, name, metrics = max(candidates, key=lambda c: c[:2])
            fit_gain = metrics["fit"]["restored"]-metrics["fit"]["lost"]
            assessment_gain = metrics["assessment"]["restored"]-metrics["assessment"]["lost"]
            if assessment_gain >= 0 and (fit_gain > 0 or args.competition and fit_gain == 0 and assessment_gain > 0):
                chosen.append((family, -neg_strength, name))
        report["dev_weights"] = {name: dict(zip(feature_names, w.tolist())) for name, w in models.items()}
        report["chosen"] = chosen
        report["development_elapsed_seconds"] = perf_counter()-start
        save_json(output/"summary.json", report)
        if not chosen:
            print("No residual arm improved fit without assessment loss.", flush=True)
            return
        del data, items, linked, scores, observed, correction, new_logits, pool, cache_items, cache_linked
        del parent, control, state, roots, truth, predicted, evidence

        model, priors = old_model(receipt["test"]["model"])
        if not args.natural and not args.competition:
            models = fit_residuals(meta, np.arange(len(train)), paths, model, priors, ref_cfg, cfg, date_offset)
        export_candidates(cfg, ref_cfg, receipt, final, redesign, qq, catalog, train, products, index, owners,
                          meta, models, chosen, args.natural, output, report, start, competition=args.competition)


if __name__ == "__main__":
    main()
