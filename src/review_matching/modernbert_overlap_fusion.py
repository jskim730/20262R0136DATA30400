"""Overlap simulation on ModernBERT scores: add sibling-review evidence to pure CE rankings.

Inputs come from `scripts/modernbert_finetune.py score-overlap-probes`. That step takes held-out
development queries, keeps `probe_reviews` of their five reviews, retrieves Stage 1 + BM25 RRF
candidates from those reviews alone, and scores them with ModernBERT. This CPU step gives every
labeled product a reference made of its remaining reviews, so all references have the same count.
At each overlap rate, that share of probe products keeps its reference in the bank. The other
probes have no sibling, like test queries whose product is not a training product.

The base is the pure CE order. Column normalization is not simulated, because a 2,000-query
development bank is far sparser than the 19,858 test queries.
"""

import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .encoder_data import file_sha256, load_source
from .overlap_split import review_orders, take_reviews
from .paths import project_path
from .review_memory import read_json, resolve, verify_originals, write_json
from .review_overlap_probe import FEATURES as PROBE_FEATURES, compare, fit_logistic, predict, search_memory
from .submission_postprocess import checked_file


# search_memory's first column is the position in the pool, which is the CE rank here.
FEATURES = ("ce_log_rank",) + PROBE_FEATURES[1:] + ("ce_logit_gap", "ce_scored")
_CE = ("ce_log_rank", "ce_logit_gap")
CONTROLS = {
    "ce_only": _CE,
    "ce_availability": _CE + ("reference_available",),
    "ce_text": _CE + ("reference_available", "review_bank_logtail"),
    "ce_time": _CE + ("reference_available", "time_bank_logtail"),
    "ce_text_time": _CE + ("reference_available", "review_bank_logtail", "time_bank_logtail"),
    "ce_expanded_text_time": _CE + ("ce_scored", "reference_available", "tfidf_reciprocal_rank",
                                    "review_bm25_reciprocal_rank", "review_bank_logtail", "time_bank_logtail"),
}
EXPANDED = {"ce_expanded_text_time"}
COMPARISONS = (
    ("ce_only", "ce_availability"),
    ("ce_only", "ce_text"),
    ("ce_text", "ce_text_time"),
    ("ce_only", "ce_text_time"),
    ("ce_text_time", "ce_expanded_text_time"),
)


def ce_columns(logits, width):
    """Pool logits sorted descending [Q, P] -> gap to the query's best [Q, W] and a scored flag.

    Columns beyond the pool are review-retrieved products without a CE score. They get a gap
    one unit below the query's weakest pool candidate.
    """
    gap = logits - logits[:, :1]
    fill = gap[:, -1:] - 1.0
    extra = width - logits.shape[1]
    if extra < 0:
        raise ValueError("Candidate width is smaller than the scored pool")
    gaps = np.concatenate((gap, np.repeat(fill, extra, axis=1)), axis=1)
    scored = np.zeros(gaps.shape)
    scored[:, :logits.shape[1]] = 1.0
    return gaps, scored


def load_scores(folder, cfg, train_count):
    """Probe rows, CE-sorted pools and logits from a completed score-overlap-probes run."""
    execution, summary = read_json(folder / "execution.json"), read_json(folder / "summary.json")
    if execution["mode"] != "score-overlap-probes" or summary["status"] != "complete":
        raise ValueError("Use a completed score-overlap-probes run")
    probe = {"seed": cfg["seed"], "probe_reviews": cfg["probe_reviews"]}
    if execution["probe"] != probe:
        raise ValueError("The scoring run used a different review split")
    with np.load(checked_file(folder, summary, "probe_candidates.npz"), allow_pickle=False) as saved:
        rows, query_rows, chosen = saved["rows"], saved["query_rows"], saved["probe_reviews"]
    name = f"probe_epoch_{summary['epoch']:02d}_logits.npz"
    with np.load(checked_file(folder, summary, name), allow_pickle=False) as saved:
        logits = saved["scores"]
        if int(saved["completed"]) != len(rows):
            raise ValueError("Probe logits are incomplete")
    orders = review_orders(train_count, cfg["seed"])
    if (logits.shape != rows.shape or not np.isfinite(logits).all() or len(np.unique(query_rows)) != len(query_rows)
            or not np.array_equal(chosen, orders[query_rows, :cfg["probe_reviews"]])):
        raise ValueError("Probe candidates, logits and review split do not align")
    order = np.argsort(-logits, axis=1, kind="stable")
    return (query_rows, np.take_along_axis(rows, order, axis=1), np.take_along_axis(logits, order, axis=1),
            orders, execution, summary)


def method_inputs(method, rows, features, pool_width):
    width = rows.shape[1] if method in EXPANDED else pool_width
    columns = [FEATURES.index(name) for name in CONTROLS[method]]
    return rows[:, :width], features[:, :width][..., columns]


def prepare(cfg, score_run):
    """Load probes, CE-sorted pools, references and null probes in the fixed shuffled order."""
    originals = verify_originals()
    catalog, catalog_sha = load_source("catalog")
    train, train_sha = load_source("train_gold")
    position = {row["item_id"]: i for i, row in enumerate(catalog)}
    gold = np.array([position[row["item_id"]] for row in train])
    if len(np.unique(gold)) != len(train):
        raise ValueError("The simulation assumes unique gold products")
    folder = resolve(score_run)
    query_rows, pool, logits, orders, execution, score_summary = load_scores(folder, cfg, len(train))
    if not execution["smoke"]:
        cohort = resolve(cfg["cohort_run"])
        with np.load(checked_file(cohort, read_json(cohort / "summary.json"), "rrf_rows.npz")) as saved:
            if not np.array_equal(np.sort(saved["query_rows"]), np.sort(query_rows)):
                raise ValueError("Probe queries are not the held-out development split")
    rng = np.random.default_rng(cfg["seed"])
    shuffle = rng.permutation(len(query_rows))
    query_rows, pool, logits = query_rows[shuffle], pool[shuffle], logits[shuffle]
    nfit = len(query_rows) // 2
    presence_order = [rng.permutation(half) for half in np.array_split(np.arange(len(query_rows)), [nfit])]
    count = cfg["probe_reviews"]
    null_rows = np.sort(np.random.default_rng([cfg["seed"], 1]).choice(
        np.setdiff1d(np.arange(len(train)), query_rows), min(cfg["null_probes"], len(train) - len(query_rows)),
        replace=False))
    return SimpleNamespace(
        originals=originals, catalog_size=len(catalog), catalog_sha=catalog_sha, train_sha=train_sha,
        gold=gold, query_rows=query_rows, qgold=gold[query_rows], pool=pool, logits=logits, nfit=nfit,
        presence_order=presence_order, null_rows=null_rows, score_summary=score_summary,
        probes=[take_reviews(train[q], orders[q, :count]) for q in query_rows],
        references=[take_reviews(row, order[count:]) for row, order in zip(train, orders, strict=True)],
        null_probes=[take_reviews(train[i], orders[i, :count]) for i in null_rows])


def scenario_features(ctx, cfg, rate):
    """Overlap mask, bank size, candidate rows [Q, W] and FEATURES [Q, W, F] at one overlap rate."""
    present = np.zeros(len(ctx.probes), dtype=bool)
    for half in ctx.presence_order:
        present[half[:round(rate * len(half))]] = True
    keep = np.ones(len(ctx.gold), dtype=bool)
    keep[ctx.query_rows[~present]] = False
    refs = [ctx.references[i] for i in np.flatnonzero(keep)]
    null_own = (np.cumsum(keep) - 1)[ctx.null_rows]
    rows, evidence, _, _, null_report = search_memory(
        refs, ctx.probes, ctx.gold[keep], ctx.pool, cfg, ctx.catalog_size, ctx.null_probes, null_own)
    gaps, scored = ce_columns(ctx.logits, rows.shape[1])
    features = np.concatenate((evidence, gaps[..., None], scored[..., None]), axis=2)
    return present, int(keep.sum()), rows, features, null_report


def run(cfg, score_run):
    ctx = prepare(cfg, score_run)
    catalog_sha, train_sha, score_summary = ctx.catalog_sha, ctx.train_sha, ctx.score_summary
    query_rows, pool, logits, nfit, null_rows = ctx.query_rows, ctx.pool, ctx.logits, ctx.nfit, ctx.null_rows
    qgold, count = ctx.qgold, cfg["probe_reviews"]
    base = pool[:, :10]
    natural_hit = (pool == qgold[:, None]).any(axis=1)
    assessment = np.arange(len(qgold)) >= nfit
    result = {
        "config": cfg, "originals_verified": ctx.originals, "score_run": str(score_run),
        "score_identity": score_summary["identity"], "epoch": score_summary["epoch"],
        "fit_queries": nfit, "assessment_queries": int(assessment.sum()), "probe_reviews": count,
        "reference_reviews": 5 - count, "pool_depth": pool.shape[1],
        "base_assessment_recall_at_10": float((base[assessment] == qgold[assessment, None]).any(axis=1).mean()),
        "pool_assessment_recall": float(natural_hit[assessment].mean()),
        "features": list(FEATURES), "controls": {k: list(v) for k, v in CONTROLS.items()}, "scenarios": {},
        "input_sha256": {"catalog": catalog_sha, "train": train_sha},
    }
    main_fits = {}
    arrays = {"query_rows": query_rows, "gold": qgold, "pool": pool, "logits": logits, "null_rows": null_rows}
    rates = [cfg["fit_overlap"]] + [rate for rate in cfg["overlap_rates"] if rate != cfg["fit_overlap"]]
    for rate in rates:
        present, bank_size, rows, features, null_report = scenario_features(ctx, cfg, rate)
        scenario = {"bank_products": bank_size, "fit_overlap_count": int(present[:nfit].sum()),
                    "assessment_overlap_count": int(present[nfit:].sum()), "null_calibration": null_report,
                    "union_new_matches_outside_pool": int(
                        (assessment & ~natural_hit & (rows == qgold[:, None]).any(axis=1)).sum()),
                    "methods": {}, "comparisons": {}}
        result["scenarios"][str(rate)] = scenario
        predicted = {}
        for method, names in CONTROLS.items():
            items, inputs = method_inputs(method, rows, features, pool.shape[1])
            fit = fit_logistic(inputs[:nfit], items[:nfit], qgold[:nfit], cfg["logistic_l2"])
            ranking = predict(inputs, items, fit)
            predicted[method] = ranking
            scenario["methods"][method] = {
                "vs_pure_ce": compare(base, ranking, qgold, present, nfit, cfg),
                "coefficients_standardized": dict(zip(names, map(float, fit[2][:-1]))),
                "hits_outside_pool": int((assessment & ~natural_hit & (ranking == qgold[:, None]).any(axis=1)).sum()),
            }
            if rate == cfg["fit_overlap"]:
                main_fits[method] = fit
            else:
                frozen = predict(inputs, items, main_fits[method])
                scenario["methods"][method]["frozen_at_main_rate_vs_pure_ce"] = compare(
                    base, frozen, qgold, present, nfit, cfg)
        for before, after in COMPARISONS:
            scenario["comparisons"][f"{after}_vs_{before}"] = compare(
                predicted[before], predicted[after], qgold, present, nfit, cfg)
        arrays[f"present_{round(rate * 100)}"] = present
        print(f"overlap={rate:.2f} bank={bank_size} confirmed=({present[:nfit].sum()}, {present[nfit:].sum()})",
              flush=True)
    return result, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/modernbert_overlap_probe.json")
    parser.add_argument("--score-run", required=True, help="Completed score-overlap-probes run folder")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    config_path = resolve(args.config)
    cfg = read_json(config_path)
    rates = cfg["overlap_rates"]
    if cfg["fit_overlap"] not in rates or len(set(rates)) != len(rates) or not all(0 < rate < 1 for rate in rates):
        parser.error("Provide unique overlap rates in (0,1) including fit_overlap")
    if not 1 <= cfg["probe_reviews"] <= 4 or cfg["memory_depth"] < 1:
        parser.error("Invalid review split or memory depth")
    if not 100 <= cfg["null_probes"] <= 10000 or cfg["null_bins"] < 1000:
        parser.error("Invalid null calibration settings")
    output = project_path("runs_dir") / args.run_id
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    result, arrays = run(cfg, args.score_run)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        np.savez_compressed(staged / "fusion.npz", **arrays)
        result["artifact_sha256"] = {"fusion.npz": file_sha256(staged / "fusion.npz")}
        result["code_sha256"] = file_sha256(Path(__file__))
        result["config_sha256"] = file_sha256(config_path)
        write_json(staged / "summary.json", result)
        staged.rename(output)
    print(f"Saved {output}")
