"""Pre-registered experiment: helpful-vote and verified-purchase sibling evidence in the final fusion.

See docs/meta_evidence_fusion_preregistration.md. The fusion's sibling evidence (presence, text tail,
time tail) gets two more tails computed the same way as the time tail: the query's mean log1p helpful
votes and its verified-purchase share, each compared with every bank reference, and expressed as
-log10 of the share of the bank at least as close as the candidate's own reference.

dev:  fit on the fit half of the 45% overlap simulation, evaluate on the assessment half (no column
      normalization), paired bootstrap against the six-feature baseline.
test: refit on all 2,000 probes, apply to R2_FULL Top-500 test scores, column normalization at the
      submitted strength (and the pre-registered strength 2 as secondary), write the CSVs.
"""

import argparse
from types import SimpleNamespace

import numpy as np

from ..common.io import file_sha256, fingerprint, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory, run_folder, seed_runtime
from ..common.submission import write_submission
from ..reranker.candidates import Retrieval
from ..reranker.expansion import config_at, dataset
from ..reranker.expansion_evaluation import (Evidence, fusion_inputs, join_probe_scores, read_scores,
                                             temperature_for)
from ..reranker.overlap_split import review_orders, take_reviews
from ..reranker.test_expansion import load_expansion, read_part
from ..retrieval.stage2_rrf import load_policy
from .calibration import fit_states, frozen_logistic, fused, METHOD, probe_view, rank_fusion_strengths
from .overlap_evidence import fit_logistic, upper_tail

CONFIG = "configs/meta_evidence_fusion.json"
META = ("helpful", "verified")


def review_meta(rows):
    """[N, 2] per review set: mean log1p(helpful_vote) and verified-purchase share."""
    return np.array([[np.mean([np.log1p(r["helpful_vote"]) for r in row["reviews"]]),
                      np.mean([bool(r["verified_purchase"]) for r in row["reviews"]])] for row in rows],
                    dtype=np.float64)


class MetaEvidence:
    """Evidence with two extra tails; `features` returns [..., 5]: presence, text, time, helpful, verified."""

    def __init__(self, references, queries, gold, idf_training_rows, options, arm):
        self.base = Evidence(references, queries, gold, idf_training_rows, options)
        self.bank_meta, self.query_meta = review_meta(references), review_meta(queries)
        self.gold, self.chunk, self.arm = gold, options["chunk"], arm

    def features(self, positions, rows, keep, catalog_size):
        base = self.base.features(positions, rows, keep, catalog_size)
        if self.arm == "baseline":
            return base
        bank = np.flatnonzero(keep)
        lookup = np.full(catalog_size, -1, dtype=np.int32)
        lookup[self.gold[bank]] = np.arange(len(bank))
        reference = lookup[rows]
        has, safe = reference >= 0, np.maximum(reference, 0)
        extra = np.zeros((*rows.shape, len(META)))
        for start in range(0, len(positions), self.chunk):
            sl = slice(start, start + self.chunk)
            p = positions[sl]
            for j in range(len(META)):
                gaps = -np.abs(self.query_meta[p, j, None] - self.bank_meta[bank, j][None, :])
                tail = upper_tail(gaps, np.take_along_axis(gaps, safe[sl], axis=1))
                extra[sl, :, j] = np.where(has[sl], tail, 0.0)
        return np.concatenate((base, extra), axis=-1)


def dev_memory(cfg, retrieval, data, arm):
    train = retrieval.data.train
    order = review_orders(len(train), cfg["probe"]["seed"])
    refs = [take_reviews(row, indices[3:]) for row, indices in zip(train, order, strict=True)]
    queries = [take_reviews(train[q], order[q, :3]) for q in data.indices]
    return MetaEvidence(refs, queries, retrieval.gold, retrieval.train, cfg["tfidf"], arm)


def test_memory(cfg, retrieval, data, arm):
    source = retrieval.data
    all_rows = np.arange(len(source.train))
    queries = [source.queries[i] for i in data.indices]
    memory = MetaEvidence(source.train, queries, retrieval.gold, all_rows, cfg["tfidf"], arm)
    evidence = memory.features(np.arange(len(queries)), data.rows, np.ones(len(all_rows), bool), len(source.catalog))
    return [source.query_ids[i] for i in data.indices], evidence


def bootstrap(delta, samples, seed):
    draws = np.random.default_rng(seed).integers(0, len(delta), size=(samples, len(delta)))
    means = delta[draws].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def load_dev(cfg, retrieval, options):
    dev = dataset(cfg, retrieval, "probe", "all", False)
    parts = []
    for half in ("fit", "assessment"):
        cohort = dataset(cfg, retrieval, "probe", half, False)
        values, receipt, _ = read_scores(options["proxy_runs"][half], cfg, cohort, "probe", half, retrieval)
        if receipt["arm"] != "R2" or receipt["epoch"] != 1:
            raise ValueError("Proxy dev scores must come from R2 epoch 1")
        parts.append(values)
    return dev, join_probe_scores(*parts, dev.rows)


def hits(view, state, ks=(1, 10)):
    rows, raw, evidence, _, gold = view
    items, features = fusion_inputs(rows, raw, evidence, state[1], METHOD)
    order = np.argsort(-fused(features, state[0]), axis=1, kind="stable")
    ranked = np.take_along_axis(items, order, axis=1)
    return {k: (ranked[:, :k] == gold[:, None]).any(axis=1) for k in ks}


def development(cfg, retrieval, options):
    dev, scores = load_dev(cfg, retrieval, options)
    memories = {arm: dev_memory(cfg, retrieval, dev, arm) for arm in ("baseline", "meta")}
    fit_pos, ass_pos = np.flatnonzero(dev.fit), np.flatnonzero(~dev.fit)
    rate, l2, boot = cfg["probe"]["fit_overlap"], cfg["probe"]["logistic_l2"], options["bootstrap"]
    states = {}
    for arm, memory in memories.items():
        view, visible = probe_view(cfg, retrieval, dev, scores, memory, fit_pos, rate)
        states[arm] = fit_states(view, np.arange(len(fit_pos)), visible, fit_logistic, l2)
    report = {"fit_overlap": rate, "fit_queries": len(fit_pos), "assessment_queries": len(ass_pos),
              "feature_order": ["ce_rank", "ce_gap", "presence", "text", "time", *META, "rrf"],
              "weights": {arm: s[0][2].tolist() for arm, s in states.items()},
              "temperatures": {arm: {"ce_t": s[1], "fusion_t": s[2]} for arm, s in states.items()}, "rates": {}}
    for overlap in options["overlap_rates"]:
        attached = dev.present[str(overlap)][ass_pos]
        result = {arm: hits(probe_view(cfg, retrieval, dev, scores, memories[arm], ass_pos, overlap)[0], states[arm])
                  for arm in states}
        entry = {"attached_queries": int(attached.sum())}
        for k in (1, 10):
            for arm in states:
                entry[f"recall_at_{k}_{arm}"] = float(result[arm][k].mean())
            delta = (result["meta"][k].astype(float) - result["baseline"][k]) * 100
            entry[f"delta_at_{k}_points"] = float(delta.mean())
            entry[f"delta_at_{k}_ci"] = bootstrap(delta, boot["samples"], boot["seed"])
            entry[f"delta_at_{k}_wins_losses"] = [int((delta > 0).sum()), int((delta < 0).sum())]
            entry[f"delta_at_{k}_attached"] = float(delta[attached].mean()) if attached.any() else None
            entry[f"delta_at_{k}_unattached"] = float(delta[~attached].mean())
        report["rates"][str(overlap)] = entry
    primary = report["rates"][str(rate)]
    others = [report["rates"][str(r)]["delta_at_10_points"] for r in options["overlap_rates"] if r != rate]
    report["pass"] = bool(primary["delta_at_10_ci"][0] > 0 and all(d >= 0 for d in others))
    return report


def deployment(cfg, retrieval, options):
    """Refit both arms on all 2,000 probes like the final calibration; the baseline must reproduce the archive."""
    dev, scores = load_dev(cfg, retrieval, options)
    fit_pos, ass_pos = np.flatnonzero(dev.fit), np.flatnonzero(~dev.fit)
    rate, l2 = cfg["probe"]["fit_overlap"], cfg["probe"]["logistic_l2"]
    states, views = {}, {}
    for arm in ("baseline", "meta"):
        memory = dev_memory(cfg, retrieval, dev, arm)
        fit_view, fit_visible = probe_view(cfg, retrieval, dev, scores, memory, fit_pos, rate)
        held, held_visible = probe_view(cfg, retrieval, dev, scores, memory, ass_pos, rate)
        view = tuple(np.concatenate((a, b)) for a, b in zip(fit_view, held, strict=True))
        visible = np.concatenate((fit_visible, held_visible))
        states[arm] = fit_states(view, np.arange(len(view[0])), visible, fit_logistic, l2, np.arange(len(fit_pos)))
        views[arm] = view
    reference = frozen_logistic(resolve(options["final_calibration_run"]))
    base_fit, base_ce, base_fusion = states["baseline"]
    if not all(np.allclose(a, b, rtol=1e-6, atol=1e-9) for a, b in
               zip((*base_fit, base_ce, base_fusion), (*reference[0], *reference[1:]))):
        raise ValueError("Baseline refit does not reproduce the archived final calibration")
    return states, views["meta"]


def validity(dev_view, test_evidence_meta, test_items_top1, owned_top1, confident):
    """Helpful/verified tails: dev true siblings vs dev owned negatives vs confident test top-1 train products."""
    rows, _, evidence, _, gold = dev_view
    has = evidence[..., 0] > 0
    sib = (rows == gold[:, None]) & has
    neg = ~(rows == gold[:, None]) & has
    out = {}
    for j, name in enumerate(META):
        col = 3 + j
        test_vals = test_evidence_meta[..., col][np.arange(len(test_items_top1)), test_items_top1]
        out[name] = {"dev_sibling_median": float(np.median(evidence[..., col][sib])),
                     "dev_owned_negative_median": float(np.median(evidence[..., col][neg])),
                     "test_confident_top1_median": float(np.median(test_vals[owned_top1 & confident])),
                     "test_confident_pairs": int((owned_top1 & confident).sum())}
    return out


def test_submission(cfg, retrieval, options, states, dev_view, output):
    final = read_json(resolve(options["final_submission_config"]))
    record = read_json(resolve(final["result_record"]))
    selected = record["submissions"][final["result_id"]]
    base, wide, tail, base_cfg, tail_cfg = load_expansion(
        cfg, retrieval, SimpleNamespace(base_candidates=final["base_candidates"], expansion=final["expansion"]))
    head, _, head_sha = read_part(resolve(final["base_scores"]), base_cfg, base, retrieval)
    extra, _, tail_sha = read_part(resolve(final["tail_scores"]), tail_cfg, tail, retrieval)
    if (head_sha, tail_sha) != (record["score_inputs"]["top200"]["sha256"], record["score_inputs"]["201_500"]["sha256"]):
        raise ValueError("Test scores differ from the submitted R2_FULL scores")
    raw = np.concatenate((head, extra), axis=1)
    query_ids, evidence = test_memory(cfg, retrieval, wide, "meta")
    catalog_ids = retrieval.data.catalog_ids
    strengths = [selected["column_norm_strength"], *options["secondary_strengths"]]
    report = {"candidate_depth": int(wide.rows.shape[1]),
              "reference_submission_sha256": selected["submission_sha256"], "files": {}}
    for arm, features_of in (("baseline", evidence[..., :3]), ("meta", evidence)):
        fit, ce_t, fusion_t = states[arm]
        items, features = fusion_inputs(wide.rows, raw, features_of, ce_t, METHOD)
        scores = fused(features, fit)
        ranked = rank_fusion_strengths(items, scores, len(catalog_ids), fusion_t, strengths)
        for name, top in ranked.items():
            path = output / f"{arm}_{name}.csv"
            write_submission(path, query_ids, catalog_ids, top)
            report["files"][f"{arm}_{name}"] = file_sha256(path)
        if arm == "baseline":
            order = np.argsort(-scores, axis=1, kind="stable")
            ordered = np.take_along_axis(scores, order, axis=1)
            margin = ordered[:, 0] - ordered[:, 1]
            confident = margin >= np.quantile(margin, 0.9)
            ce_order = np.argsort(-raw, axis=1, kind="stable")
            sorted_evidence = np.take_along_axis(evidence, ce_order[..., None], axis=1)
            top1 = order[:, 0]
            owned = sorted_evidence[np.arange(len(top1)), top1, 0] > 0
            report["validity"] = validity(dev_view, sorted_evidence, top1, owned, confident)
    primary = f"baseline_fusion_then_column_norm_strength_{selected['column_norm_strength']:g}"
    report["baseline_reproduces_submission"] = report["files"][primary] == selected["submission_sha256"]
    if not report["baseline_reproduces_submission"]:
        raise ValueError("Baseline arm does not reproduce the submitted CSV")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("dev", "test"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    options = read_json(resolve(args.config))
    cfg = config_at(options["document_expansion_config"])
    cfg.update(stage2_rrf=load_policy(options["stage2_rrf_config"]),
               stage2_probe_run=options["stage2_probe_run"], stage2_five_run=options["stage2_five_run"])
    seed_runtime(cfg["base"]["seed"], args.cpu_threads)
    verify_originals()
    retrieval = Retrieval(cfg["base"])
    output = run_directory(args.run_id)
    with lock_run(output):
        run_folder(output, {"mode": args.mode, "options": options, "config_sha256": cfg["sha256"]}, False)
        if args.mode == "dev":
            report = development(cfg, retrieval, options)
        else:
            if not read_json(resolve(options["dev_result"]))["pass"]:
                raise ValueError("The pre-registered development gate did not pass; no test submission")
            states, dev_view = deployment(cfg, retrieval, options)
            report = {"weights": {arm: s[0][2].tolist() for arm, s in states.items()},
                      "temperatures": {arm: {"ce_t": s[1], "fusion_t": s[2]} for arm, s in states.items()},
                      **test_submission(cfg, retrieval, options, states, dev_view, output)}
        report["identity"] = fingerprint(options)
        save_json(output / "summary.json", report)
    print(output)
