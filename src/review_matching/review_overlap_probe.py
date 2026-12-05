"""Simulate partial query overlap with disjoint two-review probes and three-review references.

Candidate evidence covers raw review TF-IDF cosine, review retrieval ranks, and three features
meant to keep their meaning when review counts change (the test compares five against five):

* review_bank_logtail: -log10 of the share of bank references at least as similar to the probe
  as the candidate's reference. A non-sibling's share is uniform at any review count.
* time_bank_logtail: the same tail for |median review year difference|, smaller is closer.
* review_null_logp: -log10 P(S >= s), where S is the cosine between held-out training products'
  unused reviews and other products' references at the same review counts (an exact null).

Missing references contribute zero. A length-shift check fits on shorter probes and assesses on
the usual two-review probes, to see which features survive a change in review count.
"""

import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .bm25 import BM25Config, BM25Index, review_query
from .dense import paired_comparison
from .encoder_data import file_sha256, load_source
from .paths import project_path
from .review_memory import (
    insert_memory, load_memory_config, nearest_rows, read_json, resolve, review_bags,
    tfidf_rows, tfidf_vocabulary, verify_originals, write_json,
)
from .submission_postprocess import checked_file, paired, top_ten


FEATURES = (
    "catalog_log_reciprocal_rank", "reference_available", "review_cosine",
    "review_cosine_squared", "tfidf_reciprocal_rank", "review_bm25_reciprocal_rank",
    "review_bank_logtail", "review_null_logp", "time_bank_logtail",
)
_BASE = ("catalog_log_reciprocal_rank", "reference_available")
_RAW = ("review_cosine", "review_cosine_squared")
_RANKS = ("tfidf_reciprocal_rank", "review_bm25_reciprocal_rank")
_CALIBRATED = ("review_bank_logtail", "review_null_logp")
CONTROLS = {
    "availability_only": _BASE,
    "candidate_cosine": _BASE + _RAW,
    "expanded": _BASE + _RAW + _RANKS,
    "time_only": _BASE + ("time_bank_logtail",),
    "calibrated": _BASE + _CALIBRATED,
    "calibrated_time": _BASE + _CALIBRATED + ("time_bank_logtail",),
    "expanded_calibrated_time": _BASE + _RANKS + _CALIBRATED + ("time_bank_logtail",),
}
# Methods that may rank review-retrieved products outside the catalog pool.
EXPANDED = {"expanded", "expanded_calibrated_time"}
# (before, after) pairs on the same queries.
COMPARISONS = (
    ("availability_only", "candidate_cosine"),
    ("candidate_cosine", "expanded"),
    ("candidate_cosine", "calibrated"),
    ("calibrated", "calibrated_time"),
    ("candidate_cosine", "calibrated_time"),
    ("expanded", "expanded_calibrated_time"),
)
SHIFT_METHODS = ("candidate_cosine", "calibrated", "calibrated_time", "expanded", "expanded_calibrated_time")
YEAR_MS = 365.25 * 86400 * 1000


def partition_reviews(rows, query_rows, rng, null_rows=()):
    """Split each product's five reviews into two probe reviews and three reference reviews.

    Every product gets a reference. Query products and null products keep their other two
    reviews as a probe. One permutation is drawn per product whatever is requested, so the
    split does not depend on null_rows.
    """
    probes, nulls, references = {}, {}, []
    targets, extra = set(query_rows.tolist()), set(np.asarray(null_rows, dtype=np.int64).tolist())
    if targets & extra:
        raise ValueError("Null products must not be probe products")
    for i, row in enumerate(rows):
        reviews = row["reviews"]
        if len(reviews) != 5:
            raise ValueError("Expected exactly five reviews per training query")
        order = rng.permutation(len(reviews))
        references.append({"reviews": [reviews[j] for j in order[2:]]})
        if i in targets:
            normalized = {" ".join(r["text"].casefold().split()) for r in reviews}
            if len(normalized) != 5 or "" in normalized:
                raise ValueError("A probe has duplicate or empty reviews")
            probes[i] = {"reviews": [reviews[j] for j in order[:2]]}
        elif i in extra:
            nulls[i] = {"reviews": [reviews[j] for j in order[:2]]}
    return [probes[i] for i in query_rows], references, [nulls[i] for i in null_rows]


def shorten(probes, count):
    return [{"reviews": p["reviews"][:count]} for p in probes]


def median_years(rows):
    return np.array([np.median([r["timestamp"] for r in row["reviews"]]) for row in rows],
                    dtype=np.float64) / YEAR_MS


def upper_tail(scores, picked):
    """-log10 of the share of each row's [B] scores that are >= each picked value [Q, K]."""
    ordered = np.sort(scores, axis=1)
    count = np.empty(picked.shape, dtype=np.int64)
    for i, (row, values) in enumerate(zip(ordered, picked)):
        count[i] = scores.shape[1] - np.searchsorted(row, values, side="left")
    return -np.log10(np.maximum(count, 1) / scores.shape[1])


def candidate_evidence(scores, gaps, reference):
    """Cosine, text tail, and time tail per candidate for one chunk of probes.

    scores and gaps are [Q, B] cosines and |median year differences| to every bank reference.
    reference [Q, K] holds each candidate's bank row, or -1 when it has none (zero evidence).
    """
    has = reference >= 0
    safe = np.maximum(reference, 0)
    cosine = np.take_along_axis(scores, safe, axis=1)
    text = upper_tail(scores, cosine)
    time = upper_tail(-gaps, np.take_along_axis(-gaps, safe, axis=1))
    return np.where(has, cosine, 0.0), np.where(has, text, 0.0), np.where(has, time, 0.0)


def to_bin(values, bins):
    return np.clip((np.asarray(values) * bins).astype(np.int64), 0, bins - 1)


def null_logp(values, survival, total):
    """-log10 P(null cosine >= value) at bin resolution, with a +1 floor."""
    return -np.log10((1 + survival[to_bin(values, len(survival))]) / (1 + total))


def null_distribution(nulls, memory, own, null_years, bank_years, bins, chunk):
    """Null cosines between held-out products' probes and *other* products' references.

    own[i] is null probe i's own bank row (its true sibling). It is excluded from the null and
    reported as a positive diagnostic at the same review counts. Returns survival counts per
    cosine bin (pairs in bin >= b), the number of null pairs, and the diagnostics.
    """
    memory_t = memory.T.tocsc()
    counts = np.zeros(bins, dtype=np.int64)
    best_other, positive = np.empty(len(own)), np.empty(len(own))
    text_rank, time_rank = np.empty(len(own), dtype=np.int64), np.empty(len(own), dtype=np.int64)
    for start in range(0, nulls.shape[0], chunk):
        sl = slice(start, start + chunk)
        scores = (nulls[sl] @ memory_t).toarray()
        local, mine = np.arange(len(scores)), own[sl]
        positive[sl] = scores[local, mine]
        text_rank[sl] = (scores >= positive[sl, None]).sum(axis=1)
        gaps = np.abs(null_years[sl, None] - bank_years[None, :])
        time_rank[sl] = (gaps <= gaps[local, mine][:, None]).sum(axis=1)
        scores[local, mine] = -np.inf
        best_other[sl] = scores.max(axis=1)
        counts += np.bincount(to_bin(scores[np.isfinite(scores)], bins), minlength=bins)
    survival = np.cumsum(counts[::-1])[::-1]
    total = int(counts.sum())
    report = {
        "null_probes": len(own), "null_pairs": total, "bins": bins,
        "best_other_logp_quantiles": {str(q): float(np.quantile(null_logp(best_other, survival, total), q))
                                      for q in (0.5, 0.9, 0.99)},
        "positive": {
            "null_logp_median": float(np.median(null_logp(positive, survival, total))),
            "text_rank1": float((text_rank == 1).mean()),
            "text_top10": float((text_rank <= 10).mean()),
            "time_rank_median": float(np.median(time_rank)),
            "time_top1pct": float((time_rank <= 0.01 * memory.shape[0]).mean()),
        },
    }
    return survival, total, report


def search_catalog(catalog, probes, cfg, depth):
    index = BM25Index(catalog, cfg)
    return np.stack([index.search(review_query(q, cfg.review_separator), depth)[0] for q in probes])


def search_memory(references, probes, gold, pool, cfg, catalog_size, nulls, null_own):
    depth = cfg["memory_depth"]
    options = load_memory_config(resolve(cfg["tfidf_config"]))
    options_bm25 = BM25Config(**cfg["review_bm25"])
    bank_docs = [{"item_id": str(p), "title": review_query(r, options_bm25.review_separator)}
                 for p, r in zip(gold, references, strict=True)]
    bm25 = gold[search_catalog(bank_docs, probes, options_bm25, depth)]
    del bank_docs
    bags = review_bags(references + probes, options["token_pattern"])
    vocab, idf = tfidf_vocabulary(bags, options["min_df"], options["max_df_fraction"])
    matrix = tfidf_rows(bags, vocab, idf)
    del bags
    memory, queries = matrix[:len(gold)], matrix[len(gold):]
    _, neighbors = nearest_rows(queries, memory, depth, options["chunk"])
    tfidf = gold[neighbors]

    # Preserve every catalog candidate. Remove cross-source duplicates from the appended slots.
    raw_rows = np.column_stack((pool, tfidf, bm25))
    rows = np.full_like(raw_rows, -1)
    for i, row in enumerate(raw_rows):
        unique = list(dict.fromkeys(row.tolist()))
        rows[i, :len(unique)] = unique
    lookup = np.full(catalog_size, -1, dtype=np.int64)
    lookup[gold] = np.arange(len(gold))
    reference = np.where(rows >= 0, lookup[np.maximum(rows, 0)], -1)
    bank_years, probe_years = median_years(references), median_years(probes)
    cosine, text_tail, time_tail = (np.zeros(rows.shape) for _ in range(3))
    memory_t = memory.T.tocsc()
    for start in range(0, len(rows), options["chunk"]):
        sl = slice(start, start + options["chunk"])
        scores = (queries[sl] @ memory_t).toarray()
        gaps = np.abs(probe_years[sl, None] - bank_years[None, :])
        cosine[sl], text_tail[sl], time_tail[sl] = candidate_evidence(scores, gaps, reference[sl])
    null_matrix = tfidf_rows(review_bags(nulls, options["token_pattern"]), vocab, idf)
    survival, total, report = null_distribution(null_matrix, memory, null_own, median_years(nulls),
                                                bank_years, cfg["null_bins"], options["chunk"])
    ranks = -np.log(np.minimum(np.arange(rows.shape[1]) + 1, pool.shape[1] + 1))
    features = np.zeros((*rows.shape, len(FEATURES)))
    features[..., 0] = ranks
    features[..., 1] = reference >= 0
    features[..., 2] = cosine
    features[..., 3] = np.square(cosine)
    for col, found in enumerate((tfidf, bm25), start=4):
        same = rows[:, :, None] == found[:, None, :]
        features[..., col] = (same / np.arange(1, depth + 1)).sum(axis=2)
    features[..., 6] = text_tail
    features[..., 7] = np.where(reference >= 0, null_logp(cosine, survival, total), 0.0)
    features[..., 8] = time_tail
    return rows, features, tfidf, bm25, report


def fit_logistic(features, rows, gold, l2):
    """Calibrate item-level evidence on natural candidate pairs from the fit half."""
    valid = rows >= 0
    y = (rows == gold[:, None])[valid].astype(np.float64)
    evidence = features[valid]
    mean = evidence.mean(axis=0)
    scale = evidence.std(axis=0)
    scale[scale == 0] = 1.0
    evidence = (evidence - mean) / scale

    def loss(params):
        scores = evidence @ params[:-1] + params[-1]
        residual = expit(scores) - y
        cost = (np.logaddexp(0, scores) - scores * y).sum() + l2 / 2 * (params[:-1] @ params[:-1])
        gradient = np.r_[evidence.T @ residual + l2 * params[:-1], residual.sum()]
        return cost / len(y), gradient / len(y)

    fit = minimize(loss, np.zeros(features.shape[-1] + 1), jac=True, method="L-BFGS-B",
                   options={"gtol": 1e-9, "maxiter": 300, "ftol": 1e-12})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Logistic fit failed: {fit.message}")
    return mean, scale, fit.x


def predict(features, rows, fit):
    mean, scale, params = fit
    scores = ((features - mean) / scale) @ params[:-1] + params[-1]
    order = top_ten(rows, np.where(rows >= 0, scores, -np.inf))
    if (order < 0).any() or (np.diff(np.sort(order, axis=1), axis=1) == 0).any():
        raise ValueError("Invalid candidates in Top-10")
    return order


def compare(reference, predicted, gold, present, fit_count, cfg):
    result = {}
    assess = np.arange(len(gold)) >= fit_count
    for label, mask in (("overall", assess), ("overlap", assess & present), ("no_overlap", assess & ~present)):
        measured = paired(reference[mask], predicted[mask], gold[mask])
        after = (predicted[mask] == gold[mask, None]).any(axis=1)
        before = (reference[mask] == gold[mask, None]).any(axis=1)
        measured["paired_delta_95_interval"] = paired_comparison(
            np.where(after, 1, 11), np.where(before, 1, 11), cfg["seed"],
            cfg["bootstrap_samples"],
        )["paired_bootstrap_95_interval"]
        result[label] = measured
    return result


def method_inputs(method, rows, features, pool_width):
    width = rows.shape[1] if method in EXPANDED else pool_width
    columns = [FEATURES.index(name) for name in CONTROLS[method]]
    return rows[:, :width], features[:, :width][..., columns]


def run(cfg):
    originals = verify_originals()
    catalog, catalog_sha = load_source("catalog")
    train, train_sha = load_source("train_gold")
    position = {row["item_id"]: i for i, row in enumerate(catalog)}
    gold = np.array([position[row["item_id"]] for row in train])
    if len(np.unique(gold)) != len(train):
        raise ValueError("The simulation assumes unique gold products")
    cohort = resolve(cfg["cohort_run"])
    cohort_summary = read_json(cohort / "summary.json")
    inputs = cohort_summary["retrieval"]["inputs"]
    if inputs["catalog_sha256"] != catalog_sha or inputs["train_gold_sha256"] != train_sha:
        raise ValueError("Cohort dataset provenance differs")
    cohort_path = checked_file(cohort, cohort_summary, "rrf_rows.npz")
    rng = np.random.default_rng(cfg["seed"])
    with np.load(cohort_path) as saved:
        query_rows = rng.permutation(saved["query_rows"])
    fit_rows, assess_rows = np.array_split(np.arange(len(query_rows)), 2)
    if len(np.unique(query_rows)) != len(query_rows) or (query_rows < 0).any() or (query_rows >= len(train)).any():
        raise ValueError("Invalid probe cohort")
    # Nested masks keep the overlap cases in a lower-rate run present at higher rates.
    presence_order = [rng.permutation(half) for half in (fit_rows, assess_rows)]
    # A separate stream keeps every probe and reference identical to runs without nulls.
    null_rows = np.sort(np.random.default_rng([cfg["seed"], 1]).choice(
        np.setdiff1d(np.arange(len(train)), query_rows), cfg["null_probes"], replace=False))
    probes, references, null_probes = partition_reviews(train, query_rows, rng, null_rows)
    qgold = gold[query_rows]
    catalog_cfg_path = resolve(cfg["catalog_bm25_config"])
    tfidf_cfg_path = resolve(cfg["tfidf_config"])
    catalog_cfg = BM25Config.load(catalog_cfg_path)
    pool = search_catalog(catalog, probes, catalog_cfg, cfg["pool_depth"])
    base = pool[:, :10]
    natural_hit = (pool == qgold[:, None]).any(axis=1)
    nfit = len(fit_rows)
    result = {
        "config": cfg, "originals_verified": originals, "fit_queries": nfit,
        "assessment_queries": len(assess_rows), "probe_reviews": 2, "reference_reviews": 3,
        "base_assessment_recall_at_10": float((base[assess_rows] == qgold[assess_rows, None]).any(axis=1).mean()),
        "catalog_pool_assessment_recall": float(natural_hit[assess_rows].mean()),
        "features": list(FEATURES), "controls": {k: list(v) for k, v in CONTROLS.items()}, "scenarios": {},
        "input_sha256": {"catalog": catalog_sha, "train": train_sha, "cohort_npz": file_sha256(cohort_path),
                         "catalog_bm25_config": file_sha256(catalog_cfg_path), "tfidf_config": file_sha256(tfidf_cfg_path)},
    }
    main_fits = {}
    arrays = {"query_rows": query_rows, "gold": qgold, "catalog_pool": pool, "null_rows": null_rows}
    rates = [cfg["fit_overlap"]] + [rate for rate in cfg["overlap_rates"] if rate != cfg["fit_overlap"]]
    for rate in rates:
        present = np.zeros(len(probes), dtype=bool)
        for half in presence_order:
            present[half[:round(rate * len(half))]] = True
        keep = np.ones(len(gold), dtype=bool)
        keep[query_rows[~present]] = False
        if not np.array_equal(np.isin(qgold, gold[keep]), present):
            raise ValueError("Actual coverage differs from requested coverage")
        refs = [references[i] for i in np.flatnonzero(keep)]
        null_own = (np.cumsum(keep) - 1)[null_rows]
        rows, features, tfidf, bm25, null_report = search_memory(
            refs, probes, gold[keep], pool, cfg, len(catalog), null_probes, null_own)
        scenario = {"bank_products": int(keep.sum()), "fit_overlap_count": int(present[:nfit].sum()),
                    "assessment_overlap_count": int(present[nfit:].sum()), "null_calibration": null_report,
                    "memory_search": {}, "reranking": {}, "comparisons": {}}
        result["scenarios"][str(rate)] = scenario
        assessment = np.arange(len(qgold)) >= nfit
        paired_refs = assessment & present
        for name, neighbors in (("tfidf", tfidf), ("review_bm25", bm25)):
            hits = neighbors == qgold[:, None]
            promoted, _ = insert_memory(base, neighbors[:, :1], np.ones((len(base), 1)), 1)
            scenario["memory_search"][name] = {
                "match_recall_among_overlapping": {str(k): float(hits[paired_refs, :k].any(axis=1).mean())
                                                   for k in sorted({1, min(5, neighbors.shape[1]), neighbors.shape[1]})},
                "new_matches_outside_catalog_pool": int((assessment & ~natural_hit & hits.any(axis=1)).sum()),
                "insert_first_at_rank10": compare(base, promoted, qgold, present, nfit, cfg),
            }
        scenario["union_new_matches_outside_catalog_pool"] = int(
            (assessment & ~natural_hit & (rows == qgold[:, None]).any(axis=1)).sum()
        )
        predicted = {}
        for method, names in CONTROLS.items():
            items, evidence = method_inputs(method, rows, features, pool.shape[1])
            fit = fit_logistic(evidence[:nfit], items[:nfit], qgold[:nfit], cfg["logistic_l2"])
            ranking = predict(evidence, items, fit)
            predicted[method] = ranking
            scenario["reranking"][method] = {
                "fit_this_rate": compare(base, ranking, qgold, present, nfit, cfg),
                "coefficients_standardized": dict(zip(names, map(float, fit[2][:-1]))),
                "hits_outside_catalog_pool": int(
                    (assessment & ~natural_hit & (ranking == qgold[:, None]).any(axis=1)).sum()
                ),
            }
            if rate == cfg["fit_overlap"]:
                main_fits[method] = fit
            else:
                frozen = predict(evidence, items, main_fits[method])
                scenario["reranking"][method]["fit_at_main_rate"] = compare(base, frozen, qgold, present, nfit, cfg)
        for before, after in COMPARISONS:
            scenario["comparisons"][f"{after}_vs_{before}"] = compare(
                predicted[before], predicted[after], qgold, present, nfit, cfg)
        if rate == cfg["fit_overlap"] and cfg.get("shift_probe_reviews"):
            scenario["length_shift"] = length_shift(
                cfg, catalog, catalog_cfg, refs, probes, null_probes, null_own, gold[keep],
                qgold, present, nfit, base, rows, features, pool.shape[1], predicted)
        rate_key = str(round(rate * 100))
        arrays.update({f"present_{rate_key}": present, f"tfidf_{rate_key}": tfidf, f"review_bm25_{rate_key}": bm25})
        print(f"overlap={rate:.2f} bank={len(refs)} confirmed=({present[:nfit].sum()}, {present[nfit:].sum()})", flush=True)
    return result, arrays


def length_shift(cfg, catalog, catalog_cfg, refs, probes, null_probes, null_own, bank_gold,
                 qgold, present, nfit, base, rows, features, pool_width, in_distribution):
    """Fit on shorter probes, assess on the usual probes. Mimics fitting at 2v3 and testing at 5v5."""
    count = cfg["shift_probe_reviews"]
    short, short_nulls = shorten(probes, count), shorten(null_probes, count)
    pool = search_catalog(catalog, short, catalog_cfg, cfg["pool_depth"])
    rows_s, features_s, _, _, report = search_memory(
        refs, short, bank_gold, pool, cfg, len(catalog), short_nulls, null_own)
    fit_half = np.arange(len(qgold)) < nfit
    out = {
        "fit_probe_reviews": count, "assessed_probe_reviews": len(probes[0]["reviews"]),
        "fit_half_base_recall_at_10": {
            "short": float((pool[fit_half, :10] == qgold[fit_half, None]).any(axis=1).mean()),
            "usual": float((base[fit_half] == qgold[fit_half, None]).any(axis=1).mean()),
        },
        "null_calibration_short": report, "methods": {},
    }
    for method in SHIFT_METHODS:
        items_s, evidence_s = method_inputs(method, rows_s, features_s, pool_width)
        fit = fit_logistic(evidence_s[:nfit], items_s[:nfit], qgold[:nfit], cfg["logistic_l2"])
        items, evidence = method_inputs(method, rows, features, pool_width)
        shifted = predict(evidence, items, fit)
        out["methods"][method] = {
            "shifted_fit": compare(base, shifted, qgold, present, nfit, cfg),
            "shifted_vs_in_distribution": compare(in_distribution[method], shifted, qgold, present, nfit, cfg),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/review_overlap_probe.json")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    config_path = resolve(args.config)
    cfg = read_json(config_path)
    rates = cfg["overlap_rates"]
    if cfg["fit_overlap"] not in rates or len(set(rates)) != len(rates) or not all(0 < rate < 1 for rate in rates):
        parser.error("Provide unique overlap rates in (0,1) including fit_overlap")
    if not 1 <= cfg["memory_depth"] <= cfg["pool_depth"] or cfg["pool_depth"] < 10:
        parser.error("Invalid search depth")
    if not 100 <= cfg["null_probes"] <= 10000 or cfg["null_bins"] < 1000:
        parser.error("Invalid null calibration settings")
    if cfg.get("shift_probe_reviews") not in (None, 1):
        parser.error("shift_probe_reviews must be 1 or null")
    output = project_path("runs_dir") / args.run_id
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    result, arrays = run(cfg)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        np.savez_compressed(staged / "retrieval.npz", **arrays)
        result["artifact_sha256"] = {"retrieval.npz": file_sha256(staged / "retrieval.npz")}
        result["code_sha256"] = file_sha256(Path(__file__))
        result["config_sha256"] = file_sha256(config_path)
        write_json(staged / "summary.json", result)
        staged.rename(output)
    print(f"Saved {output}")
