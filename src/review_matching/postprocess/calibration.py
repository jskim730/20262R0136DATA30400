"""Fit the final fusion and column-normalization temperatures on the R2 dev probes.

R2_FULL trains on the dev queries, so its dev scores are in-sample. The fusion weights F and the
temperatures T (CE logits) and T_F (fused scores) are fitted on the out-of-sample R2 checkpoint
(same recipe on 18,000 queries) and then applied unchanged to the R2_FULL test logits."""

import argparse

import numpy as np

from ..common.io import fingerprint, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory, run_folder, seed_runtime
from .column_norm import column_penalty, top_ten
from .overlap_evidence import fit_logistic
from ..reranker.candidates import Retrieval
from ..reranker.expansion import config_at, dataset
from ..reranker.expansion_evaluation import (dev_evidence, Evidence, fusion_inputs, join_probe_scores, logits_for,
                                             read_scores, scenario, temperature_for)
from ..retrieval.stage2_rrf import load_policy


METHOD = "ce_text_time_rrf"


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


def probe_view(cfg, retrieval, dev, dev_scores, memory, positions, rate):
    owner, evidence = scenario(retrieval, dev, memory, positions, rate)
    rows = dev.rows[positions]
    return (rows, logits_for(dev_scores, owner)[positions], evidence, dev.baseline[positions],
            retrieval.gold[dev.indices[positions]]), owner[rows]


def rank_fusion_strengths(items, scores, size, fusion_t, strengths):
    scaled, penalty, _ = column_penalty(items, scores, size, fusion_t)
    return {f"fusion_then_column_norm_strength_{strength:g}": top_ten(items, scaled - strength * penalty)
            for strength in strengths}


def full_checkpoint(train_run, options):
    """Return the epoch-1 SHA of a completed, non-smoke full-data training run (R2_FULL unless the
    options name another full arm, e.g. A3_FULL)."""
    folder = resolve(train_run)
    receipt, summary = (read_json(folder / name) for name in ("execution.json", "summary.json"))
    if (receipt["arm"] != options.get("full_arm", "R2_FULL") or receipt["smoke"] or summary["identity"] != fingerprint(receipt)
            or receipt["plan"]["groups"] != options["queries"] or summary["steps"] != options["updates"]
            or receipt["reference_bank"] != "train_and_dev" or len(summary["epochs"]) != 1):
        raise ValueError("Pass the completed full-data training run")
    return summary["epochs"][0]["sha256"]


def calibrate(cfg, retrieval, options, fit_scores, assessment_scores):
    """Logistic fusion on the 45% overlap view of all 2,000 dev probes; temperatures on the fit half."""
    dev = dataset(cfg, retrieval, "probe", "all", False)
    if not options.get("proxy_dev_checkpoint_sha256"):
        raise ValueError("Register the proxy checkpoint SHA-256 (the 18k arm's epoch 1) before calibrating")
    parts, receipts, hashes = [], [], []
    for half, path in (("fit", fit_scores), ("assessment", assessment_scores)):
        cohort = dataset(cfg, retrieval, "probe", half, False)
        values, receipt, summary = read_scores(path, cfg, cohort, "probe", half, retrieval)
        if (receipt["arm"] != options["proxy_dev_arm"] or receipt["epoch"] != 1
                or receipt["checkpoint_sha256"] != options["proxy_dev_checkpoint_sha256"]):
            raise ValueError(f"Proxy dev scores must come from the registered {options['proxy_dev_arm']} checkpoint")
        parts.append(values)
        receipts.append(receipt)
        hashes.append(summary["artifact_sha256"]["scores.npz"])
    dev_scores = join_probe_scores(*parts, dev.rows)
    memory = dev_evidence(cfg, retrieval, dev)
    fit_pos, ass_pos = np.flatnonzero(dev.fit), np.flatnonzero(~dev.fit)
    rate = cfg["probe"]["fit_overlap"]
    fit_view, fit_visible = probe_view(cfg, retrieval, dev, dev_scores, memory, fit_pos, rate)
    held, held_visible = probe_view(cfg, retrieval, dev, dev_scores, memory, ass_pos, rate)
    combined = tuple(np.concatenate((left, right)) for left, right in zip(fit_view, held, strict=True))
    visible = np.concatenate((fit_visible, held_visible))
    fit, ce_t, fusion_t = fit_states(combined, np.arange(len(combined[0])), visible, fit_logistic,
                                     cfg["probe"]["logistic_l2"], np.arange(len(fit_pos)))
    return {"dev_checkpoint_sha256": receipts[0]["checkpoint_sha256"], "dev_scores_sha256": hashes,
            "fusion_method": METHOD, "fit_queries": len(fit_pos), "assessment_queries": len(ass_pos),
            "deployment": {"logistic": {"T": ce_t, "T_F": fusion_t, "fit": [part.tolist() for part in fit]}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="configs/modernbert_document_expansion.json")
    parser.add_argument("--stage2-rrf-config", default="configs/contriever_stage2_rrf.json")
    parser.add_argument("--stage2-probe-run", required=True, help="Stage 2 RRF dev probe run (B0 epoch 2)")
    parser.add_argument("--stage2-five-run", required=True, help="Five-review dev snapshot")
    parser.add_argument("--fit-scores", required=True, help="R2 epoch 1 dev scores, fit half")
    parser.add_argument("--assessment-scores", required=True, help="R2 epoch 1 dev scores, assessment half")
    parser.add_argument("--continuation-config", default="configs/dnew_continuation_full.json")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    cfg = config_at(args.config)
    cfg.update(stage2_rrf=load_policy(args.stage2_rrf_config),
               stage2_probe_run=args.stage2_probe_run, stage2_five_run=args.stage2_five_run)
    options = read_json(resolve(args.continuation_config))["full_data"]
    seed_runtime(cfg["base"]["seed"], args.cpu_threads)
    verify_originals()
    retrieval = Retrieval(cfg["base"])
    output = run_directory(args.run_id)
    with lock_run(output):
        run_folder(output, {"args": vars(args), "config_sha256": cfg["sha256"]}, False)
        report = calibrate(cfg, retrieval, options, args.fit_scores, args.assessment_scores)
        save_json(output / "r2full_dev.json", report)
    print(output)
