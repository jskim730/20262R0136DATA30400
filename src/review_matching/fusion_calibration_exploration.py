"""R2_FULL proxy calibration and K10 head-to-head postprocessing."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .category_hierarchy import seed_runtime
from .contriever_stage2_rrf import load_policy
from .dense_experiment import read_json, resolve
from .document_expansion import config_at, dataset, verify_originals
from .document_expansion_evaluation import (Evidence, dev_evidence, fusion_inputs, join_probe_scores,
                                            logits_for, paired, read_scores, scenario, temperature_for)
from .document_expansion_scoring import stage2_test_cohort
from .encoder_data import file_sha256
from .full_data_export import check_proxy, full_checkpoint
from .lora_training import run_directory
from .modernbert_candidates import Retrieval, lock_run, save_json
from .modernbert_ranking import gold_ranks
from .review_memory import write_submission
from .review_overlap_probe import fit_logistic
from .stage2_test_expansion import load_expansion, read_part
from .submission_postprocess import column_penalty, top_ten


METHOD = "ce_text_time_rrf"


@dataclass(frozen=True)
class Policy:
    order: str
    family: str
    multiplier: float
    strength: float


def listwise_fit(features, rows, gold, l2):
    # Conditional likelihood across a query's natural candidates. Queries whose
    # gold was not retrieved still count in held-out R@10.
    labeled = rows == gold[:, None]
    found = labeled.any(axis=1)
    if not found.any() or np.any(rows < 0):
        raise ValueError("Listwise fitting requires dense candidate rows with some gold hits")
    mean, scale = features.mean(axis=(0, 1)), features.std(axis=(0, 1))
    scale[scale == 0] = 1
    x = (features[found] - mean) / scale
    labels = labeled[found]
    gold_x = x[labels]
    count = len(x)

    def objective(weights):
        scores = x @ weights
        log_norm = logsumexp(scores, axis=1)
        probs = np.exp(scores - log_norm[:, None])
        loss = (log_norm - gold_x @ weights).sum() + l2 * (weights @ weights) / 2
        gradient = np.einsum("qk,qkf->f", probs - labels, x) + l2 * weights
        return loss / count, gradient / count

    fit = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B")
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Listwise fit failed: {fit.message}")
    return mean, scale, np.r_[fit.x, 0.]


def fused(features, fit):
    mean, scale, weights = fit
    return ((features - mean) / scale) @ weights[:-1] + weights[-1]


def frozen_logistic(previous):
    fitted = read_json(previous / "r2full_dev.json")["deployment"]["logistic"]
    return tuple(np.asarray(part, dtype=np.float64) for part in fitted["fit"]), fitted["T"], fitted["T_F"]


def test_evidence(cfg, retrieval, data):
    source = retrieval.data
    all_rows = np.arange(len(source.train))
    queries = [source.queries[i] for i in data.indices]
    memory = Evidence(source.train, queries, retrieval.gold, all_rows, cfg["tfidf"])
    evidence = memory.features(np.arange(len(queries)), data.rows, np.ones(len(all_rows), bool), len(source.catalog))
    return [source.query_ids[i] for i in data.indices], evidence


def fit_states(data, indices, visible, family, l2, temperature_indices=None):
    rows, raw, evidence, baseline, gold = data
    measure = indices if temperature_indices is None else temperature_indices
    ce_t = temperature_for(raw[measure], baseline[measure], visible[measure])
    items, features = fusion_inputs(rows[indices], raw[indices], evidence[indices], ce_t, METHOD)
    fit = family(features, items, gold[indices], l2)
    _, t_features = fusion_inputs(rows[measure], raw[measure], evidence[measure], ce_t, METHOD)
    ce_order = np.argsort(-raw[measure], axis=1, kind="stable")
    aligned_baseline = np.take_along_axis(baseline[measure], ce_order, axis=1)
    aligned_visible = np.take_along_axis(visible[measure], ce_order, axis=1)
    fusion_t = temperature_for(fused(t_features, fit), aligned_baseline, aligned_visible)
    return fit, ce_t, fusion_t


def rank_policy(rows, raw, evidence, catalog_size, policy, state):
    fit, ce_t, fusion_t = state
    if policy.order == "ce_first":
        logits, penalty, _ = column_penalty(rows, raw, catalog_size, ce_t * policy.multiplier)
        items, features = fusion_inputs(rows, logits - policy.strength * penalty, evidence, 1., METHOD)
        return top_ten(items, fused(features, fit))
    items, features = fusion_inputs(rows, raw, evidence, ce_t, METHOD)
    logits, penalty, _ = column_penalty(items, fused(features, fit), catalog_size, fusion_t * policy.multiplier)
    return top_ten(items, logits - policy.strength * penalty)


def probe_view(cfg, retrieval, dev, dev_scores, memory, positions, rate):
    owner, evidence = scenario(retrieval, dev, memory, positions, rate)
    rows = dev.rows[positions]
    return (rows, logits_for(dev_scores, owner)[positions], evidence, dev.baseline[positions],
            retrieval.gold[dev.indices[positions]]), owner[rows]


def calibration(cfg, retrieval, options, spec, dev, proxy):
    parts, receipts, hashes = [], [], []
    for half, field in (("fit", "fit_scores"), ("assessment", "assessment_scores")):
        cohort = dataset(cfg, retrieval, "probe", half, False)
        values, receipt, summary = read_scores(spec[field], cfg, cohort, "probe", half, retrieval)
        parts.append(values)
        receipts.append(receipt)
        hashes.append(summary["artifact_sha256"]["scores.npz"])
    if proxy:
        check_proxy(receipts, read_json(resolve("configs/dnew_continuation_full.json"))["full_data"])
    elif any(receipt["arm"] != "R3_RAW" for receipt in receipts):
        raise ValueError("K10 requires the R3_RAW dev logits")
    if receipts[0]["checkpoint_sha256"] != receipts[1]["checkpoint_sha256"]:
        raise ValueError("Dev score halves use different checkpoints")

    dev_scores = join_probe_scores(*parts, dev.rows)
    memory = dev_evidence(cfg, retrieval, dev)
    fit_pos, ass_pos = np.flatnonzero(dev.fit), np.flatnonzero(~dev.fit)
    rate = cfg["probe"]["fit_overlap"]
    fit_data, visible = probe_view(cfg, retrieval, dev, dev_scores, memory, fit_pos, rate)
    size = len(retrieval.data.catalog)
    l2 = cfg["probe"]["logistic_l2"]
    families = {"logistic": fit_logistic, "listwise": listwise_fit}
    default = {order: Policy(order, "logistic", 1., cfg["column_strength"])
               for order in ("ce_first", "fusion_first")}
    grid = [
        Policy(order, family, factor, strength)
        for order in default
        for family in families
        for factor in options["temperature_multipliers"]
        for strength in (options["fusion_first_strengths"] if order == "fusion_first" else [cfg["column_strength"]])
    ]
    counts = dict.fromkeys(grid, 0)
    folds = np.array_split(np.random.default_rng(cfg["probe"]["seed"]).permutation(len(fit_pos)), 2)
    for training, validation in (folds, folds[::-1]):
        states = {name: fit_states(fit_data, training, visible, method, l2)
                  for name, method in families.items()}
        rows, raw, evidence, _, gold = (value[validation] for value in fit_data)
        for policy in grid:
            ranked = rank_policy(rows, raw, evidence, size, policy, states[policy.family])
            counts[policy] += int((gold_ranks(ranked, gold) <= 10).sum())

    def choose(order):
        return max((p for p in grid if p.order == order),
                   key=lambda p: (counts[p], p.family == "logistic",
                                  -abs(p.multiplier - 1), -abs(p.strength - cfg["column_strength"])))

    selected = {order: choose(order) for order in default}
    states = {name: fit_states(fit_data, np.arange(len(fit_pos)), visible, method, l2)
              for name, method in families.items()}
    assessment, all_data = {}, None
    for overlap in options["assessment_overlap_rates"]:
        held, held_visible = probe_view(cfg, retrieval, dev, dev_scores, memory, ass_pos, overlap)
        if overlap == rate:
            all_data = (tuple(np.concatenate((left, right)) for left, right in zip(fit_data, held, strict=True)),
                        np.concatenate((visible, held_visible)))
        rows, raw, evidence, _, gold = held
        present = dev.present[str(overlap)][ass_pos]
        base_ranks, results = {}, {}
        for order, policy in default.items():
            ranked = rank_policy(rows, raw, evidence, size, policy, states[policy.family])
            base_ranks[order] = gold_ranks(ranked, gold)
        for order, policy in selected.items():
            ranked = rank_policy(rows, raw, evidence, size, policy, states[policy.family])
            ranks = gold_ranks(ranked, gold)
            results[order] = {"baseline_r10": float((base_ranks[order] <= 10).mean()),
                              "selected_r10": float((ranks <= 10).mean()),
                              "comparison": paired(cfg, ranks, base_ranks[order], present)}
        results["fusion_first_vs_ce_first"] = paired(
            cfg, base_ranks["fusion_first"], base_ranks["ce_first"], present)
        assessment[str(overlap)] = results

    def eligible(order):
        deltas = {overlap: values[order]["comparison"]["overall"]["delta_recall@10"]
                  for overlap, values in assessment.items()}
        return deltas[str(rate)] > 0 and min(deltas.values()) >= 0

    accepted = {order: eligible(order) for order in selected}
    combined, combined_visible = all_data
    deployment = {
        name: fit_states(combined, np.arange(len(combined[0])), combined_visible, method, l2,
                         np.arange(len(fit_pos)))
        for name, method in families.items()
    }
    report = {
        "dev_checkpoint_sha256": receipts[0]["checkpoint_sha256"], "dev_scores_sha256": hashes,
        "fit_queries": len(fit_pos), "assessment_queries": len(ass_pos),
        "grid": [{**asdict(policy), "fit_oof_hits_at_10": counts[policy]} for policy in grid],
        "selected": {order: asdict(policy) for order, policy in selected.items()},
        "assessment": assessment, "eligible": accepted,
        "deployment": {name: {"T": t, "T_F": tf, "fit": [part.tolist() for part in fit]}
                       for name, (fit, t, tf) in deployment.items()},
    }
    return default, selected, deployment, report


def export(options, cfg, retrieval, output, calibrations):
    base, wide, tail, base_cfg, tail_cfg = load_expansion(
        cfg, retrieval, SimpleNamespace(base_candidates=options["base_candidates"], expansion=options["k10"]["expansion"]))
    full_spec, k10_spec = options["r2full"], options["k10"]
    full, full_receipt, full_sha = read_part(full_spec["base_scores"], base_cfg, base, retrieval)
    head, first, head_sha = read_part(k10_spec["base_scores"], base_cfg, base, retrieval)
    extra, second, extra_sha = read_part(k10_spec["tail_scores"], tail_cfg, tail, retrieval)
    train_cfg = read_json(resolve("configs/dnew_continuation_full.json"))["full_data"]
    if full_receipt["arm"] != "R2_FULL" or full_receipt["checkpoint_sha256"] != full_checkpoint(full_spec["train_run"], train_cfg):
        raise ValueError("Wrong R2_FULL test checkpoint")
    keys = ("arm", "epoch", "checkpoint_sha256", "settings", "code_sha256")
    if first["arm"] != "R3_RAW" or any(first[key] != second[key] for key in keys):
        raise ValueError("K10 base and tail score receipts differ")
    if first["checkpoint_sha256"] != calibrations["k10"][3]["dev_checkpoint_sha256"]:
        raise ValueError("K10 dev and test checkpoint differ")
    source = retrieval.data
    qids, evidence = test_evidence(cfg, retrieval, wide)
    report = {"references_reproduced": {}, "outputs": {},
              "test_scores_sha256": {"r2full": full_sha, "k10_head": head_sha, "k10_tail": extra_sha}}
    with TemporaryDirectory(dir=output) as scratch:
        for name, data, raw in (("r2full", base, full), ("k10", wide, np.concatenate((head, extra), axis=1))):
            default, selected, deployment, dev_report = calibrations[name]
            features = evidence[:, :data.rows.shape[1]]
            cache = {}

            def rank(policy):
                if policy not in cache:
                    cache[policy] = rank_policy(data.rows, raw, features, len(source.catalog), policy,
                                                deployment[policy.family])
                return cache[policy]

            reference = read_json(resolve(options[name]["reference"]))["artifact_sha256"]
            checks = {"ce_first": "column_norm_fusion.csv"} if name == "r2full" else {
                "ce_first": "A_column_norm_fusion.csv", "fusion_first": "B_fusion_then_column_norm.csv"}
            for order, filename in checks.items():
                path = Path(scratch) / filename
                write_submission(path, qids, source.catalog_ids, rank(default[order]))
                if file_sha256(path) != reference[filename]:
                    raise ValueError(f"Failed to reproduce {name} {filename}")
                report["references_reproduced"][f"{name}/{filename}"] = reference[filename]

            variants = {"r2full_top200_fusion_then_column_norm.csv": default["fusion_first"]} if name == "r2full" else {}
            for order, policy in selected.items():
                if dev_report["eligible"][order]:
                    variants[f"{name}_{order}_tuned.csv"] = policy
            for filename, policy in variants.items():
                baseline = rank(default["ce_first" if name == "r2full" else policy.order])
                ranked = rank(policy)
                path = Path(scratch) / filename
                write_submission(path, qids, source.catalog_ids, ranked)
                report["outputs"][filename] = {
                    "sha256": file_sha256(path), "policy": asdict(policy), "queries": len(qids),
                    "top1_changed": int(np.count_nonzero(ranked[:, 0] != baseline[:, 0])),
                    "top1_duplicate_excess": int(len(ranked) - len(np.unique(ranked[:, 0]))),
                    "baseline_top1_duplicate_excess": int(len(baseline) - len(np.unique(baseline[:, 0]))),
                }
        for filename in report["outputs"]:
            (Path(scratch) / filename).replace(output / filename)
    return report


def adjustment_sweep(options, cfg, retrieval, output, previous):
    # Freeze all upstream scores. Each variant changes just one parameter in
    # the post-F column normalization of the submitted Top-200 reference.
    reference = read_json(previous / "summary.json")
    fit, ce_t, fusion_t = frozen_logistic(previous)
    strength = cfg["column_strength"]
    cfg = {**cfg, "stage2_test_run": options["base_candidates"]}
    data = stage2_test_cohort(cfg, retrieval, False)
    raw, receipt, score_sha = read_part(options["r2full"]["base_scores"], cfg, data, retrieval)
    if receipt["arm"] != "R2_FULL" or score_sha != reference["test_scores_sha256"]["r2full"]:
        raise ValueError("The sweep requires the original R2_FULL Top-200 logits")

    source = retrieval.data
    size = len(source.catalog)
    qids, evidence = test_evidence(cfg, retrieval, data)
    items, features = fusion_inputs(data.rows, raw, evidence, ce_t, METHOD)
    scores = fused(features, fit)
    scaled, penalty, _ = column_penalty(items, scores, size, fusion_t)
    baseline = top_ten(items, scaled - strength * penalty)

    baseline_name = "r2full_top200_fusion_then_column_norm.csv"
    expected_hash = reference["outputs"][baseline_name]["sha256"]
    report = {"baseline": str(previous / baseline_name), "baseline_sha256": expected_hash,
              "base_scores_sha256": score_sha, "queries": len(qids), "candidate_depth": items.shape[1],
              "T": ce_t, "T_F": fusion_t, "column_strength": strength, "outputs": {}}
    with TemporaryDirectory(dir=output) as scratch:
        baseline_path = Path(scratch) / baseline_name
        write_submission(baseline_path, qids, source.catalog_ids, baseline)
        if file_sha256(baseline_path) != expected_hash:
            raise ValueError("Failed to reproduce the R2_FULL fusion-first baseline")

        variants = [
            (f"temperature_{factor:g}x.csv", fusion_t * factor, strength)
            for factor in options["temperature_multipliers"] if factor != 1
        ] + [
            (f"strength_{value:g}.csv", fusion_t, value)
            for value in options["fusion_first_strengths"] if value != strength
        ]
        for name, temperature, value in variants:
            logits, mass_penalty = (scaled, penalty) if temperature == fusion_t else column_penalty(
                items, scores, size, temperature)[:2]
            ranked = top_ten(items, logits - value * mass_penalty)
            path = Path(scratch) / name
            write_submission(path, qids, source.catalog_ids, ranked)
            report["outputs"][name] = {
                "T_F": temperature, "column_strength": value, "sha256": file_sha256(path),
                "ordered_top10_changed": int(np.any(ranked != baseline, axis=1).sum()),
                "top1_changed": int((ranked[:, 0] != baseline[:, 0]).sum()),
            }
        for name in report["outputs"]:
            (Path(scratch) / name).replace(output / name)
    return report


def rank_fusion_strengths(items, scores, size, fusion_t, strengths):
    scaled, penalty, _ = column_penalty(items, scores, size, fusion_t)
    return {f"fusion_then_column_norm_strength_{strength:g}": top_ten(items, scaled - strength * penalty)
            for strength in strengths}


def rank_depth(rows, raw, evidence, size, state, ce_column_strength, strengths):
    fit, ce_t, fusion_t = state
    raw_items, features = fusion_inputs(rows, raw, evidence, ce_t, METHOD)
    raw_fusion = fused(features, fit)
    del features
    scaled, penalty, _ = column_penalty(rows, raw, size, ce_t)
    cn_items, cn_features = fusion_inputs(rows, scaled - ce_column_strength * penalty, evidence, 1., METHOD)
    variants = {
        "raw": raw_items[:, :10].copy(),
        "raw_fusion": top_ten(raw_items, raw_fusion),
        "column_norm": cn_items[:, :10].copy(),
        "column_norm_fusion": top_ten(cn_items, fused(cn_features, fit)),
    }
    del cn_features, cn_items
    variants.update(rank_fusion_strengths(raw_items, raw_fusion, size, fusion_t, strengths))
    return variants


def export_new_strengths(args, output, report, rows, logits, evidence, state, qids, catalog_ids):
    previous = read_json(resolve(args.reference_depth_export) / "summary.json")
    keys = ("candidate_source", "checkpoint_sha256", "score_inputs", "T", "T_F", "fusion_method")
    if any(previous[key] != report[key] for key in keys):
        raise ValueError("The strength reference must use the same candidates, checkpoint, logits, and calibration")
    fit, ce_t, fusion_t = state
    baseline = f"fusion_then_column_norm_strength_{args.reference_strength:g}"
    tested = [args.reference_strength, *args.strengths]
    report["strength_references_reproduced"] = {}
    with TemporaryDirectory(dir=output) as scratch:
        scratch = Path(scratch)
        for depth in sorted(args.depths):
            items, features = fusion_inputs(rows[:, :depth], logits[:, :depth], evidence[:, :depth], ce_t, METHOD)
            variants = rank_fusion_strengths(items, fused(features, fit), len(catalog_ids), fusion_t, tested)
            del features
            controls = previous["depths"][str(depth)]
            control_name = f"r2full_top{depth}_{baseline}.csv"
            control_path = scratch / control_name
            reference = variants.pop(baseline)
            write_submission(control_path, qids, catalog_ids, reference)
            digest = file_sha256(control_path)
            if digest != controls[control_name]["sha256"]:
                raise ValueError(f"Failed to reproduce {control_name}")
            report["strength_references_reproduced"][control_name] = digest
            files = {}
            for method, ranked in variants.items():
                name = f"r2full_top{depth}_{method}.csv"
                path = scratch / name
                write_submission(path, qids, catalog_ids, ranked)
                files[name] = {"sha256": file_sha256(path),
                               "top1_changed_vs_reference": int((ranked[:, 0] != reference[:, 0]).sum()),
                               "top10_changed_vs_reference": int(np.any(ranked != reference, axis=1).sum())}
            report["depths"][str(depth)] = files
        for files in report["depths"].values():
            for name in files:
                (scratch / name).replace(output / name)
    return report


def export_depths(options, cfg, retrieval, output, args):
    previous = resolve(args.sweep_from)
    adjustment = read_json(resolve(args.baseline_sweep) / "summary.json")
    state = frozen_logistic(previous)
    spec = options["r2full"]
    base, wide, tail, base_cfg, tail_cfg = load_expansion(
        cfg, retrieval, SimpleNamespace(base_candidates=options["base_candidates"], expansion=args.expansion))
    head, first, head_sha = read_part(spec["base_scores"], base_cfg, base, retrieval)
    extra, second, extra_sha = read_part(args.tail_scores, tail_cfg, tail, retrieval)
    train_cfg = read_json(resolve("configs/dnew_continuation_full.json"))["full_data"]
    keys = ("arm", "epoch", "checkpoint_sha256", "tokenizer_sha256", "settings", "code_sha256")
    if (first["arm"] != "R2_FULL" or first["checkpoint_sha256"] != full_checkpoint(spec["train_run"], train_cfg)
            or any(first[key] != second[key] for key in keys)):
        raise ValueError("Expanded scores must match the R2_FULL Top-200 checkpoint and settings")
    if head_sha != adjustment["base_scores_sha256"] or (adjustment["T"], adjustment["T_F"]) != state[1:]:
        raise ValueError("The Top-200 comparison must use the same scores and frozen temperatures")

    base_depth, max_depth = base.rows.shape[1], wide.rows.shape[1]
    if len(set(args.depths)) != len(args.depths) or not all(base_depth < k <= max_depth for k in args.depths):
        raise ValueError("Each requested depth must be unique and within the scored expansion")
    strengths = args.strengths
    if len(set(strengths)) != len(strengths) or any(not np.isfinite(x) or x <= 0 for x in strengths):
        raise ValueError("Column norm strengths must be positive, finite, and unique")
    qualified = adjustment["outputs"]["strength_2.5.csv"]
    winning_strength = qualified["column_strength"]
    base_strength = adjustment["column_strength"]
    winning_key = f"fusion_then_column_norm_strength_{winning_strength:g}"
    if (not args.reference_depth_export and winning_strength not in strengths) or qualified["T_F"] != state[2]:
        raise ValueError("Include the Top-200 winning strength at the original T_F")

    source = retrieval.data
    qids, evidence = test_evidence(cfg, retrieval, wide)
    size = len(source.catalog)
    logits = np.concatenate((head, extra), axis=1)
    ce_strength = cfg["column_strength"]
    report = {
        "arm": "R2_FULL", "epoch": first["epoch"], "queries": len(qids), "fusion_method": METHOD,
        "T": state[1], "T_F": state[2], "ce_first_strength": ce_strength,
        "checkpoint_sha256": first["checkpoint_sha256"],
        "score_inputs": {"base_sha256": head_sha, "tail_sha256": extra_sha},
        "candidate_source": wide.source, "depths": {},
    }
    if args.reference_depth_export:
        return export_new_strengths(args, output, report, wide.rows, logits, evidence, state, qids, source.catalog_ids)

    refs = read_json(resolve(spec["reference"]))["artifact_sha256"]
    refs = {Path(name).stem: digest for name, digest in refs.items()}
    refs[f"fusion_then_column_norm_strength_{base_strength:g}"] = adjustment["baseline_sha256"]
    refs[winning_key] = qualified["sha256"]
    report["top200_reproduced"] = refs
    control = rank_depth(base.rows, head, evidence[:, :base_depth], size, state, ce_strength,
                         [base_strength, winning_strength])
    with TemporaryDirectory(dir=output) as scratch:
        scratch = Path(scratch)
        for name, digest in refs.items():
            path = scratch / f"control_{name}.csv"
            write_submission(path, qids, source.catalog_ids, control[name])
            if file_sha256(path) != digest:
                raise ValueError(f"Failed to reproduce Top-200 {name}")
        print(f"Reproduced {len(refs)} Top-200 references", flush=True)
        for depth in sorted(args.depths):
            variants = rank_depth(wide.rows[:, :depth], logits[:, :depth], evidence[:, :depth],
                                  size, state, ce_strength, strengths)
            files = {}
            for method, ranked in variants.items():
                name = f"r2full_top{depth}_{method}.csv"
                path = scratch / name
                write_submission(path, qids, source.catalog_ids, ranked)
                files[name] = {"sha256": file_sha256(path),
                               "top10_changed_vs_top200_best": int(np.any(ranked != control[winning_key], axis=1).sum())}
            report["depths"][str(depth)] = files
            print(f"Top-{depth} validated for {len(files)} variants", flush=True)
        for files in report["depths"].values():
            for name in files:
                (scratch / name).replace(output / name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--options", default="configs/fusion_calibration_exploration.json")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--sweep-from", help="Completed calibration run used as the fixed fusion-first reference")
    parser.add_argument("--expansion", help="Scored candidate expansion for multi-depth export")
    parser.add_argument("--tail-scores", help="Completed score run for the expanded candidates")
    parser.add_argument("--baseline-sweep", help="Top-200 sweep used to verify the winning reference")
    parser.add_argument("--depths", type=int, nargs="+")
    parser.add_argument("--strengths", type=float, nargs="+")
    parser.add_argument("--reference-depth-export", help="Verify a previous depth export and emit only new strengths")
    parser.add_argument("--reference-strength", type=float, help="Previously exported strength to reproduce")
    args = parser.parse_args()
    expansion_args = (args.expansion, args.tail_scores, args.baseline_sweep, args.depths, args.strengths)
    if any(expansion_args) and (not all(expansion_args) or not args.sweep_from):
        parser.error("Multi-depth export needs --expansion, --tail-scores, --baseline-sweep, --depths, --strengths and --sweep-from")
    if args.reference_depth_export or args.reference_strength is not None:
        if (not args.expansion or not args.reference_depth_export or args.reference_strength is None
                or not np.isfinite(args.reference_strength) or args.reference_strength <= 0
                or args.reference_strength in args.strengths):
            parser.error("Strength-only export needs a previous depth export and a positive reference strength outside --strengths")
    options = read_json(resolve(args.options))
    cfg = config_at(options["config"])
    cfg.update(stage2_rrf=load_policy(options["stage2_rrf_config"]),
               stage2_probe_run=options["stage2_probe_run"], stage2_five_run=options["stage2_five_run"])
    seed_runtime(cfg["base"]["seed"], args.cpu_threads)
    verify_originals()
    retrieval = Retrieval(cfg["base"])
    output = run_directory(args.run_id)
    with lock_run(output):
        output.mkdir(exist_ok=False)
        save_json(output / "execution.json", {"options": options, "config_sha256": cfg["sha256"],
                    "options_sha256": file_sha256(resolve(args.options)), "script_sha256": file_sha256(Path(__file__)),
                    "args": vars(args)})
        if args.expansion:
            report = export_depths(options, cfg, retrieval, output, args)
        elif args.sweep_from:
            report = adjustment_sweep(options, cfg, retrieval, output, resolve(args.sweep_from))
        else:
            dev = dataset(cfg, retrieval, "probe", "all", False)
            calibrations = {}
            for name in ("r2full", "k10"):
                calibrations[name] = calibration(cfg, retrieval, options, options[name], dev, name == "r2full")
                save_json(output / f"{name}_dev.json", calibrations[name][3])
                print(name, "dev comparison complete", calibrations[name][3]["eligible"], flush=True)
            report = export(options, cfg, retrieval, output, calibrations)
        save_json(output / "summary.json", report)
        print(output)
