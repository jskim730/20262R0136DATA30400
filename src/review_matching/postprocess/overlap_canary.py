"""5v5 canaries for the overlap-aware arms (docs/overlap_aware_training_design.md v2.1 §5.3).

`select` fixes, before any arm is trained, two sets of test queries from the R2 (18k) test Top-200
scores, the R2 fit-half fusion F and column normalization:

- overlap canary: the top-1 is an 18k training product, the pair is mutual best after column
  normalization, its sibling evidence (text + time tails) is in the top tercile of such pairs, and the
  C_new (no attachments) top-1 agrees;
- bare canary (diagnostic): the top-1 is a product without labelled reviews, mutual best and C_new
  agreement, subsampled so that its top-1 margin deciles match the overlap canary's.

The canary golds are pseudo-labels (precision ~0.9 in an external 3v2 simulation). The arms are
compared on how many they keep at top-1; nothing here is trained on.
"""

import argparse

import numpy as np

from ..common.io import file_sha256, fingerprint, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory, run_folder, seed_runtime
from ..reranker.candidates import Retrieval
from ..reranker.expansion import config_at
from ..reranker.expansion_evaluation import dev_evidence, fusion_inputs, read_scores
from ..reranker.expansion_scoring import stage2_test_cohort
from ..retrieval.stage2_rrf import load_policy
from .calibration import fit_states, fused, METHOD, probe_view, test_evidence
from .column_norm import column_penalty
from .meta_evidence import load_dev
from .overlap_evidence import fit_logistic

CONFIG = "configs/overlap_aware_evaluation.json"


def fit_half_fusion(cfg, retrieval, options):
    """Fusion F and temperatures fitted on the R2 fit-half probes at the fit overlap (no dev assessment data)."""
    dev, scores = load_dev(cfg, retrieval, options)
    fit_pos = np.flatnonzero(dev.fit)
    memory = dev_evidence(cfg, retrieval, dev)
    view, visible = probe_view(cfg, retrieval, dev, scores, memory, fit_pos, cfg["probe"]["fit_overlap"])
    return fit_states(view, np.arange(len(fit_pos)), visible, fit_logistic, cfg["probe"]["logistic_l2"])


def test_scores(path, cfg, data, retrieval, arm, sha):
    values, receipt, summary = read_scores(path, cfg, data, "test", "all", retrieval)
    if (receipt["arm"] != arm or receipt["checkpoint_sha256"] != sha or receipt["smoke"]
            or receipt["settings"]["precision"] != "float32" or summary["identity"] != fingerprint(receipt)):
        raise ValueError(f"Test scores must come from the registered {arm} checkpoint")
    return values["scores"].astype(np.float64), summary["artifact_sha256"]["scores.npz"]


def mutual_best(items, scores, size):
    """Row top-1 per query, and whether that query is also the item's best-scoring query."""
    top = np.argmax(scores, axis=1)
    best_item = items[np.arange(len(items)), top]
    column_best = np.full(size, -np.inf)
    np.maximum.at(column_best, items.ravel(), scores.ravel())
    top_score = scores[np.arange(len(items)), top]
    # Ties on the column maximum are not mutual (no unique claimer).
    claimers = np.zeros(size, dtype=np.int64)
    np.add.at(claimers, items.ravel(), (scores == column_best[items]).ravel())
    mutual = (top_score >= column_best[best_item]) & (claimers[best_item] == 1)
    return best_item, top, mutual


def margin_matched(candidates, margins, reference, seed):
    """Subsample `candidates` so that their margin deciles (cut on `reference`) match its counts."""
    edges = np.quantile(reference, np.linspace(0, 1, 11)[1:-1])
    want = np.bincount(np.searchsorted(edges, reference), minlength=10)
    have = np.searchsorted(edges, margins)
    rng = np.random.default_rng(seed)
    keep, shortfall = [], 0
    for decile in range(10):
        pool = candidates[have == decile]
        take = min(len(pool), int(want[decile]))
        shortfall += int(want[decile]) - take
        keep.append(np.sort(rng.choice(pool, take, replace=False)) if take else pool[:0])
    return np.sort(np.concatenate(keep)), shortfall


def select(cfg, retrieval, options):
    data = stage2_test_cohort(cfg, retrieval, False)
    registered = options["canary"]
    r2, r2_sha = test_scores(registered["teacher_scores"], cfg, data, retrieval, "R2", registered["teacher_sha256"])
    c_new, c_sha = test_scores(registered["control_scores"], cfg, data, retrieval, "C_new",
                               registered["control_sha256"])
    fit, ce_t, fusion_t = fit_half_fusion(cfg, retrieval, options)
    _, evidence = test_evidence(cfg, retrieval, data)
    items, features = fusion_inputs(data.rows, r2, evidence, ce_t, METHOD)
    fused_scores = fused(features, fit)
    del features
    size = len(retrieval.data.catalog)
    scaled, penalty, _ = column_penalty(items, fused_scores, size, fusion_t)
    normalized = scaled - registered["column_strength"] * penalty
    best_item, top, mutual = mutual_best(items, normalized, size)
    ordered = np.sort(normalized, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    order = np.argsort(-r2, axis=1, kind="stable")
    sorted_evidence = np.take_along_axis(evidence, order[..., None], axis=1)
    pair_evidence = sorted_evidence[np.arange(len(top)), top]
    strength = pair_evidence[:, 1] + pair_evidence[:, 2]
    control_top = data.rows[np.arange(len(top)), np.argmax(c_new, axis=1)]
    agree = control_top == best_item
    split_products = np.zeros(size, bool)
    split_products[retrieval.gold[retrieval.train]] = True
    labelled = np.zeros(size, bool)
    labelled[retrieval.gold] = True

    train_mutual = mutual & split_products[best_item]
    cut = np.quantile(strength[train_mutual], 2 / 3)
    overlap_pool = train_mutual & (strength >= cut)
    overlap = np.flatnonzero(overlap_pool & agree)
    bare_pool = np.flatnonzero(mutual & ~labelled[best_item] & agree)
    bare, shortfall = margin_matched(bare_pool, margin[bare_pool], margin[overlap], options["seed"])
    if len(overlap) < registered["min_queries"] or len(bare) < registered["min_queries"]:
        raise ValueError("Too few canary queries for a 2-point retention gate")
    return data, {
        "overlap": (overlap, best_item[overlap]), "bare": (bare, best_item[bare]),
    }, {
        "teacher_scores_sha256": r2_sha, "control_scores_sha256": c_sha,
        "fusion": {"ce_t": ce_t, "fusion_t": fusion_t, "weights": fit[2].tolist()},
        "column_strength": registered["column_strength"],
        "counts": {"queries": int(len(top)), "mutual_best": int(mutual.sum()),
                   "mutual_best_training_product": int(train_mutual.sum()),
                   "evidence_top_tercile": int(overlap_pool.sum()), "overlap_canary": int(len(overlap)),
                   "bare_pool": int(len(bare_pool)), "bare_canary": int(len(bare)),
                   "bare_margin_shortfall": shortfall},
        "evidence_tercile_cut": float(cut),
        "margin_median": {"overlap": float(np.median(margin[overlap])), "bare": float(np.median(margin[bare]))},
    }


def retention(rows, scores, query_rows, golds, canary_rows):
    """Share of canary pseudo-golds at top-1 and in the top 10 for queries `canary_rows` of a scored subset."""
    position = {int(q): i for i, q in enumerate(query_rows)}
    at = np.array([position[int(q)] for q in canary_rows])
    order = np.argsort(-scores[at], axis=1, kind="stable")
    ranked = np.take_along_axis(rows[at], order, axis=1)
    hit = ranked == np.asarray(golds)[:, None]
    return {"top1": float(hit[:, 0].mean()), "top10": float(hit[:, :10].any(axis=1).mean()),
            "hits_top1": hit[:, 0], "queries": int(len(at))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    options = read_json(resolve(args.config))
    cfg = config_at(options["document_expansion_config"])
    cfg.update(stage2_rrf=load_policy(options["stage2_rrf_config"]),
               stage2_probe_run=options["stage2_probe_run"], stage2_five_run=options["stage2_five_run"],
               stage2_test_run=options["stage2_test_run"])
    seed_runtime(cfg["base"]["seed"], args.cpu_threads)
    verify_originals()
    retrieval = Retrieval(cfg["base"])
    output = run_directory(args.run_id)
    with lock_run(output):
        run_folder(output, {"mode": "select", "options": options, "config_sha256": cfg["sha256"]}, False)
        _, sets, report = select(cfg, retrieval, options)
        overlap, bare = sets["overlap"], sets["bare"]
        union = np.union1d(overlap[0], bare[0])
        np.savez(output / "canary.npz", overlap_rows=overlap[0], overlap_items=overlap[1],
                 bare_rows=bare[0], bare_items=bare[1])
        np.savez(output / "query_subset.npz", query_rows=union)
        report.update(artifact_sha256={name: file_sha256(output / name) for name in ("canary.npz", "query_subset.npz")},
                      identity=fingerprint(options), subset_queries=int(len(union)))
        save_json(output / "summary.json", report)
    print(output)
