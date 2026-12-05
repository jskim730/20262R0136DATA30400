"""Apply sibling-review evidence from the ModernBERT overlap simulation to the Kaggle test set.

Fit: the chosen fusion method is refit on all development probes at the simulation's main overlap
rate (`modernbert_overlap_fusion.prepare` and `scenario_features`).

Test: each test query keeps its five reviews, and each training product's reference is its five
training reviews. The CE features come from the column-normalized epoch-2 test scores that made the
0.74347 submission, so the fused order adds review evidence on top of that submission. Bank tails are
per-query shares, so a non-sibling has the same null distribution as in the 3-vs-2 simulation.
True siblings should look stronger with five reviews on each side.
"""

import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from .encoder_data import file_sha256, load_source
from .modernbert_overlap_fusion import (
    CONTROLS, FEATURES, ce_columns, method_inputs, prepare, scenario_features,
)
from .paths import project_path
from .review_memory import (
    read_json, read_ranking_csv, resolve, review_bags, tfidf_rows, tfidf_vocabulary, verify_originals,
    write_json, write_submission,
)
from .review_overlap_probe import candidate_evidence, fit_logistic, median_years, predict
from .submission_postprocess import checked_file, column_penalty


# Features computed for the test pool. Review-retrieval ranks and the global null are not.
TEST_FEATURES = {"ce_log_rank", "reference_available", "review_cosine", "review_cosine_squared",
                 "review_bank_logtail", "time_bank_logtail", "ce_logit_gap", "ce_scored"}
SUBMISSION = "overlap_submission.csv"


def fit_method(method, probe_cfg, score_run):
    """Refit one fusion method on every development probe at the main overlap rate."""
    ctx = prepare(probe_cfg, score_run)
    present, bank_size, rows, features, _ = scenario_features(ctx, probe_cfg, probe_cfg["fit_overlap"])
    items, inputs = method_inputs(method, rows, features, ctx.pool.shape[1])
    fit = fit_logistic(inputs, items, ctx.qgold, probe_cfg["logistic_l2"])
    report = {"queries": len(ctx.qgold), "overlap_queries": int(present.sum()), "bank_products": bank_size,
              "overlap_rate": probe_cfg["fit_overlap"], "score_identity": ctx.score_summary["identity"]}
    return fit, report


def column_normalized(rows, logits, size, settings):
    scaled, penalty, _ = column_penalty(rows, logits, size, settings["temperature"])
    return scaled - settings["strength"] * penalty


def test_features(queries, references, bank_gold, rows, values, catalog_size, options, idf_source="all"):
    """[Q, P] candidate rows sorted by `values` -> FEATURES [Q, P, F] for a 5-vs-5 review bank.

    idf_source "all" fits the TF-IDF vocabulary on references and test queries together, as in the
    simulation. "references" fits it on the training references alone and only transforms queries,
    so one query's features do not depend on the other test queries.
    """
    if idf_source not in ("all", "references"):
        raise ValueError("idf_source must be 'all' or 'references'")
    bank_bags = review_bags(references, options["token_pattern"])
    query_bags = review_bags(queries, options["token_pattern"])
    fitted = bank_bags + query_bags if idf_source == "all" else bank_bags
    vocab, idf = tfidf_vocabulary(fitted, options["min_df"], options["max_df_fraction"])
    memory_t, probes = tfidf_rows(bank_bags, vocab, idf).T.tocsc(), tfidf_rows(query_bags, vocab, idf)
    del bank_bags, query_bags, fitted
    lookup = np.full(catalog_size, -1, dtype=np.int64)
    lookup[bank_gold] = np.arange(len(bank_gold))
    reference = lookup[rows]
    bank_years, probe_years = median_years(references), median_years(queries)
    cosine, text, time = (np.zeros(rows.shape) for _ in range(3))
    for start in range(0, len(rows), options["chunk"]):
        sl = slice(start, start + options["chunk"])
        scores = (probes[sl] @ memory_t).toarray()
        gaps = np.abs(probe_years[sl, None] - bank_years[None, :])
        cosine[sl], text[sl], time[sl] = candidate_evidence(scores, gaps, reference[sl])
    features = np.zeros((*rows.shape, len(FEATURES)))
    column = FEATURES.index
    features[..., column("ce_log_rank")] = -np.log(np.arange(1, rows.shape[1] + 1))
    features[..., column("reference_available")] = reference >= 0
    features[..., column("review_cosine")] = cosine
    features[..., column("review_cosine_squared")] = np.square(cosine)
    features[..., column("review_bank_logtail")] = text
    features[..., column("time_bank_logtail")] = time
    gap, scored = ce_columns(values, rows.shape[1])
    features[..., column("ce_logit_gap")] = gap
    features[..., column("ce_scored")] = scored
    return features


def movement(before, after, is_train, base_rank):
    """Which products entered or left each top-10, by training membership and pre-fusion rank."""
    entered, left = [], []
    for old, new in zip(before, after, strict=True):
        entered.extend(set(new.tolist()) - set(old.tolist()))
        left.extend(set(old.tolist()) - set(new.tolist()))
    ranks = np.asarray([base_rank[q][item] for q, (old, new) in enumerate(zip(before, after))
                        for item in set(new.tolist()) - set(old.tolist())], dtype=np.int64)
    entered, left = np.asarray(entered, dtype=np.int64), np.asarray(left, dtype=np.int64)
    return {
        "changed_queries": int(sum(set(o.tolist()) != set(n.tolist()) for o, n in zip(before, after))),
        "entered": len(entered), "entered_training_products": int(is_train[entered].sum()) if len(entered) else 0,
        "left_training_products": int(is_train[left].sum()) if len(left) else 0,
        "entered_from_ranks": {"11-20": int(((ranks >= 11) & (ranks <= 20)).sum()),
                               "21-50": int(((ranks >= 21) & (ranks <= 50)).sum()), "51+": int((ranks >= 51).sum())},
    }


def run(cfg, method, column_norm=True, idf_source="all"):
    if method not in CONTROLS:
        raise ValueError(f"Unknown fusion method: {method}")
    names = CONTROLS[method]
    if not set(names) <= TEST_FEATURES:
        raise ValueError(f"{method} uses features the test step does not compute")
    probe_cfg = read_json(resolve(cfg["probe_config"]))
    fit, fit_report = fit_method(method, probe_cfg, cfg["score_run"])
    originals = verify_originals()
    catalog, catalog_sha = load_source("catalog")
    train, train_sha = load_source("train_gold")
    test, test_sha = load_source("test_queries")
    catalog_ids = [row["item_id"] for row in catalog]
    query_ids = [row["query_id"] for row in test]
    position = {item: i for i, item in enumerate(catalog_ids)}
    gold = np.array([position[row["item_id"]] for row in train])
    folder = resolve(cfg["test_score_run"])
    summary = read_json(folder / "summary.json")
    with np.load(checked_file(folder, summary, "test_candidates.npz"), allow_pickle=False) as saved:
        rows = saved["rows"]
        if saved["query_ids"].tolist() != query_ids or saved["catalog_ids"].tolist() != catalog_ids:
            raise ValueError("Test candidates differ from the processed query or catalog order")
    with np.load(checked_file(folder, summary, cfg["test_logits"]), allow_pickle=False) as saved:
        logits = saved["scores"]
    if logits.shape != rows.shape or not np.isfinite(logits).all():
        raise ValueError("Test logits do not align with the candidates")
    if column_norm:
        values, baseline_csv = column_normalized(rows, logits, len(catalog_ids), cfg["column_norm"]), cfg["baseline_csv"]
    else:
        values, baseline_csv = logits.astype(np.float64), cfg["pure_ce_csv"]
    order = np.argsort(-values, axis=1, kind="stable")
    rows, values = np.take_along_axis(rows, order, axis=1), np.take_along_axis(values, order, axis=1)
    baseline = read_ranking_csv(resolve(baseline_csv), query_ids, position)
    if not np.array_equal(rows[:, :10], baseline):
        raise ValueError("The base ordering does not reproduce its baseline submission")
    references = [{"reviews": row["reviews"]} for row in train]
    queries = [{"reviews": row["reviews"]} for row in test]
    del train, test
    options = read_json(resolve(probe_cfg["tfidf_config"]))
    features = test_features(queries, references, gold, rows, values, len(catalog_ids), options, idf_source)
    items, inputs = method_inputs(method, rows, features, rows.shape[1])
    fused = predict(inputs, items, fit)
    is_train = np.zeros(len(catalog_ids), dtype=bool)
    is_train[gold] = True
    base_rank = [{item: r for r, item in enumerate(row.tolist(), start=1)} for row in rows]
    best = read_ranking_csv(resolve(cfg["best_csv"]), query_ids, position)
    mean, scale, params = fit
    result = {
        "config": cfg, "method": method, "originals_verified": originals,
        "variant": {"column_norm": column_norm, "idf_source": idf_source, "baseline_csv": baseline_csv},
        "input_sha256": {"catalog": catalog_sha, "train": train_sha, "test": test_sha},
        "fit": {**fit_report, "features": list(names), "mean": mean.tolist(), "scale": scale.tolist(),
                "coefficients_standardized": dict(zip(names, map(float, params[:-1]))),
                "intercept": float(params[-1])},
        "baseline_reproduced": True,
        "top1_training_share": {"before": float(is_train[rows[:, 0]].mean()), "after": float(is_train[fused[:, 0]].mean())},
        "top10_training_share": {"before": float(is_train[rows[:, :10]].mean()), "after": float(is_train[fused].mean())},
        "vs_baseline": movement(baseline, fused, is_train, base_rank),
        "changed_vs_best_submission": int(sum(set(o.tolist()) != set(n.tolist()) for o, n in zip(best, fused))),
        "test_evidence": {
            "queries_with_time_tail_ge_3_in_top30": float((features[:, :30, FEATURES.index("time_bank_logtail")] >= 3)
                                                          .any(axis=1).mean()),
        },
    }
    return result, fused, query_ids, catalog_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/overlap_submission.json")
    parser.add_argument("--method", help="Override the configured fusion method")
    parser.add_argument("--no-column-norm", action="store_true",
                        help="Fuse on the pure CE order (baseline: pure_ce_csv) instead of column-normalized scores")
    parser.add_argument("--idf-source", choices=("all", "references"),
                        help="Override the config: fit test TF-IDF on references and test queries (all) "
                             "or on references only")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    config_path = resolve(args.config)
    cfg = read_json(config_path)
    method = args.method or cfg["method"]
    output = project_path("runs_dir") / args.run_id
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    idf_source = args.idf_source or cfg.get("idf_source", "all")
    result, fused, query_ids, catalog_ids = run(cfg, method, not args.no_column_norm, idf_source)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        result["csv_validation"] = write_submission(staged / SUBMISSION, query_ids, catalog_ids, fused)
        result["artifact_sha256"] = {SUBMISSION: file_sha256(staged / SUBMISSION)}
        result["code_sha256"] = file_sha256(Path(__file__))
        result["config_sha256"] = file_sha256(config_path)
        write_json(staged / "summary.json", result)
        staged.rename(output)
    print(f"Saved {output}")
