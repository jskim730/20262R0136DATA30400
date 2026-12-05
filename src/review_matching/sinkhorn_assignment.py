"""Capacitated Sinkhorn assignment on the fused R2_FULL test scores (pre-registered 2026-12-04).

Each test query has one gold and test golds are distinct, so each product is the answer for at
most one query. Column normalization approximates that constraint with a single penalty whose
strength is a knob. Here the constraint is solved to convergence:

    P_qi = u_q * exp(F_qi / T_F) * v_i,  sum_i P_qi = 1,  sum_q P_qi <= capacity

by exact block coordinate ascent on the dual. Queries are ranked by F_qi / T_F + log v_i.
Design and decision rule: docs/Sinkhorn_할당_사전등록.md.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr

from .category_hierarchy import seed_runtime
from .contriever_stage2_rrf import load_policy
from .dense_experiment import read_json, resolve
from .document_expansion import config_at, verify_originals
from .document_expansion_evaluation import fusion_inputs
from .encoder_data import file_sha256
from .full_data_export import full_checkpoint
from .fusion_calibration_exploration import METHOD, frozen_logistic, fused, test_evidence
from .lora_training import run_directory
from .modernbert_candidates import Retrieval, lock_run, save_json
from .review_memory import write_submission
from .stage2_test_expansion import load_expansion, read_part
from .submission_postprocess import column_penalty, top_ten


def sinkhorn_offsets(rows, scores, temperature, capacity=1.0, tolerance=1e-6, max_iterations=5000):
    """[Q, K] candidate rows and scores -> per-entry log v offsets plus convergence diagnostics.

    Rows must hold non-negative item ids. Every query's row mass is 1 and every item's column
    mass is at most `capacity`. Items whose column constraint is slack keep log v = 0.
    """
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    if capacity <= 0 or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Capacity, tolerance and max_iterations must be positive")
    rows = np.asarray(rows)
    if rows.ndim != 2 or np.any(rows < 0):
        raise ValueError("Sinkhorn needs dense [Q, K] candidate rows")
    items, columns = np.unique(rows, return_inverse=True)
    columns = columns.reshape(rows.shape)
    log_kernel = np.asarray(scores, dtype=np.float64) / temperature
    log_kernel -= log_kernel.max(axis=1, keepdims=True)
    log_capacity = np.log(capacity)
    log_v = np.zeros(len(items))
    change = np.inf
    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        log_u = -logsumexp(log_kernel + log_v[columns], axis=1)
        demand = np.bincount(columns.ravel(), weights=np.exp(log_kernel + log_u[:, None]).ravel(),
                             minlength=len(items))
        updated = np.minimum(0.0, log_capacity - np.log(demand))
        change = float(np.max(np.abs(updated - log_v)))
        log_v = updated
        if change < tolerance:
            break
    log_u = -logsumexp(log_kernel + log_v[columns], axis=1)
    plan = np.exp(log_kernel + log_u[:, None] + log_v[columns])
    column_mass = np.bincount(columns.ravel(), weights=plan.ravel(), minlength=len(items))
    diagnostics = {
        "converged": bool(change < tolerance), "iterations": iterations, "final_max_delta_log_v": change,
        "max_column_mass": float(column_mass.max()), "max_row_mass_error": float(np.abs(plan.sum(axis=1) - 1).max()),
        "max_slackness_violation": float(np.max(np.where(log_v < 0, np.abs(column_mass - capacity), 0.0))),
        "items": len(items), "items_penalized": int((log_v < 0).sum()),
        "log_v_quantiles": {str(q): float(np.quantile(log_v, q)) for q in (0.0, 0.01, 0.1, 0.5)},
    }
    return log_v[columns], items, log_v, diagnostics


def top1_duplicate_excess(ranked):
    return int(len(ranked) - len(np.unique(ranked[:, 0])))


def load_fused(settings):
    """Rebuild the frozen K10-order inputs for R2_FULL Top-500 exactly as the depth export did."""
    options = read_json(resolve(settings["options"]))
    cfg = config_at(options["config"])
    cfg.update(stage2_rrf=load_policy(options["stage2_rrf_config"]),
               stage2_probe_run=options["stage2_probe_run"], stage2_five_run=options["stage2_five_run"])
    seed_runtime(cfg["base"]["seed"], 4)
    verify_originals()
    retrieval = Retrieval(cfg["base"])
    state = frozen_logistic(resolve(settings["sweep_from"]))
    adjustment = read_json(resolve(settings["baseline_sweep"]) / "summary.json")
    spec = options["r2full"]
    base, wide, tail, base_cfg, tail_cfg = load_expansion(
        cfg, retrieval, SimpleNamespace(base_candidates=options["base_candidates"], expansion=settings["expansion"]))
    head, first, head_sha = read_part(spec["base_scores"], base_cfg, base, retrieval)
    extra, second, extra_sha = read_part(settings["tail_scores"], tail_cfg, tail, retrieval)
    train_cfg = read_json(resolve("configs/dnew_continuation_full.json"))["full_data"]
    keys = ("arm", "epoch", "checkpoint_sha256", "tokenizer_sha256", "settings", "code_sha256")
    if (first["arm"] != "R2_FULL" or first["checkpoint_sha256"] != full_checkpoint(spec["train_run"], train_cfg)
            or any(first[key] != second[key] for key in keys)):
        raise ValueError("Expanded scores must match the R2_FULL Top-200 checkpoint and settings")
    if head_sha != adjustment["base_scores_sha256"] or (adjustment["T"], adjustment["T_F"]) != state[1:]:
        raise ValueError("Inputs differ from the frozen K10-order calibration")
    if not np.array_equal(base.rows, wide.rows[:, :base.rows.shape[1]]):
        raise ValueError("Top-500 candidates must extend the Top-200 rows")
    qids, evidence = test_evidence(cfg, retrieval, wide)
    provenance = {"checkpoint_sha256": first["checkpoint_sha256"], "candidate_source": wide.source,
                  "score_inputs": {"base_sha256": head_sha, "tail_sha256": extra_sha}}
    return (retrieval.data, qids, wide.rows, np.concatenate((head, extra), axis=1), evidence, state,
            adjustment, provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--settings", default="configs/sinkhorn_assignment.json")
    args = parser.parse_args()
    settings = read_json(resolve(args.settings))
    knobs = settings["sinkhorn"]
    output = run_directory(args.run_id)
    with lock_run(output):
        output.mkdir(exist_ok=False)
        save_json(output / "execution.json", {
            "settings": settings, "settings_sha256": file_sha256(resolve(args.settings)),
            "script_sha256": file_sha256(Path(__file__)), "args": vars(args)})
        source, qids, rows, logits, evidence, state, adjustment, provenance = load_fused(settings)
        fit, ce_t, fusion_t = state
        size = len(source.catalog)
        depth_refs = read_json(resolve(settings["depth_export"]) / "summary.json")
        if any(depth_refs[key] != provenance[key] for key in provenance):
            raise ValueError("The depth export used different candidates, checkpoint or logits")
        report = {"arm": "R2_FULL", "fusion_method": METHOD, "T": ce_t, "T_F": fusion_t,
                  "sinkhorn": knobs, "queries": len(qids), **provenance,
                  "references_reproduced": {}, "outputs": {}}
        depths = [settings["primary_depth"], *settings["report_only_depths"]]
        with TemporaryDirectory(dir=output) as scratch:
            scratch = Path(scratch)
            for depth in depths:
                items, features = fusion_inputs(rows[:, :depth], logits[:, :depth], evidence[:, :depth],
                                                ce_t, METHOD)
                scores = fused(features, fit)
                del features
                scaled, penalty, mass = column_penalty(items, scores, size, fusion_t)
                references = {}
                for strength in settings["reference_strengths"]:
                    name = f"r2full_top{depth}_fusion_then_column_norm_strength_{strength:g}.csv"
                    ranked = top_ten(items, scaled - strength * penalty)
                    path = scratch / f"control_{name}"
                    write_submission(path, qids, source.catalog_ids, ranked)
                    expected = (depth_refs["depths"].get(str(depth), {}).get(name, {}).get("sha256")
                                if depth != 200 else
                                adjustment["baseline_sha256"] if strength == adjustment["column_strength"] else None)
                    if expected is not None:
                        if file_sha256(path) != expected:
                            raise ValueError(f"Failed to reproduce {name}")
                        report["references_reproduced"][name] = expected
                    references[strength] = ranked

                offsets, product_ids, log_v, diagnostics = sinkhorn_offsets(
                    items, scores, fusion_t, knobs["capacity"], knobs["tolerance"], knobs["max_iterations"])
                if not diagnostics["converged"]:
                    raise ValueError(f"Sinkhorn did not converge at Top-{depth}: {diagnostics}")
                ranked = top_ten(items, scaled + offsets)
                name = f"r2full_top{depth}_sinkhorn.csv"
                path = scratch / name
                write_submission(path, qids, source.catalog_ids, ranked)
                rho = spearmanr(log_v, -np.log1p(mass[product_ids])).statistic
                report["outputs"][name] = {
                    "sha256": file_sha256(path), "role": "primary" if depth == settings["primary_depth"] else "report_only",
                    "depth": depth, "sinkhorn": diagnostics, "top1_duplicate_excess": top1_duplicate_excess(ranked),
                    "spearman_log_v_vs_neg_log1p_mass": float(rho),
                    "versus_strength": {
                        f"{s:g}": {"top1_duplicate_excess": top1_duplicate_excess(ref),
                                   "top1_changed": int((ranked[:, 0] != ref[:, 0]).sum()),
                                   "top10_set_changed": int(sum(set(a) != set(b) for a, b in zip(ranked.tolist(), ref.tolist())))}
                        for s, ref in references.items()},
                }
                print(f"Top-{depth}: {diagnostics['iterations']} iterations, converged={diagnostics['converged']}",
                      flush=True)
            for name in report["outputs"]:
                (scratch / name).replace(output / name)
        save_json(output / "summary.json", report)
        print(output)


if __name__ == "__main__":
    main()
