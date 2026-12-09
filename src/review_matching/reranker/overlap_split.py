"""Fixed probe/reference review split shared by the GPU scoring and CPU fusion steps.

The ModernBERT overlap simulation scores probes on GPU (`score-overlap-probes`) and adds review
evidence on CPU (`reranker.overlap_split`). Both derive each product's split from here."""

import argparse
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from ..common.io import file_sha256, read_json, resolve, verify_originals, write_json
from ..common.paths import project_path
from ..data.loading import load_source
from ..postprocess.column_norm import checked_file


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


def prepare(cfg, score_run):
    """Load the probe pools and draw the fixed fit/assessment order and overlap presence order."""
    originals = verify_originals()
    catalog, catalog_sha = load_source("catalog")
    train, train_sha = load_source("train_gold")
    position = {row["item_id"]: i for i, row in enumerate(catalog)}
    gold = np.array([position[row["item_id"]] for row in train])
    if len(np.unique(gold)) != len(train):
        raise ValueError("The simulation assumes unique gold products")
    folder = resolve(score_run)
    query_rows, pool, logits, _, execution, score_summary = load_scores(folder, cfg, len(train))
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
    null_rows = np.sort(np.random.default_rng([cfg["seed"], 1]).choice(
        np.setdiff1d(np.arange(len(train)), query_rows), min(cfg["null_probes"], len(train) - len(query_rows)),
        replace=False))
    return SimpleNamespace(
        originals=originals, catalog_sha=catalog_sha, train_sha=train_sha, query_rows=query_rows,
        qgold=gold[query_rows], pool=pool, logits=logits, nfit=nfit, presence_order=presence_order,
        null_rows=null_rows, score_summary=score_summary)


def run(cfg, score_run):
    ctx = prepare(cfg, score_run)
    result = {
        "config": cfg, "originals_verified": ctx.originals, "score_run": str(score_run),
        "score_identity": ctx.score_summary["identity"], "epoch": ctx.score_summary["epoch"],
        "fit_queries": ctx.nfit, "assessment_queries": len(ctx.query_rows) - ctx.nfit,
        "probe_reviews": cfg["probe_reviews"], "pool_depth": ctx.pool.shape[1],
        "input_sha256": {"catalog": ctx.catalog_sha, "train": ctx.train_sha},
    }
    # The array order matches the archived fusion.npz, whose SHA-256 enters the dev cohort identity.
    arrays = {"query_rows": ctx.query_rows, "gold": ctx.qgold, "pool": ctx.pool, "logits": ctx.logits,
              "null_rows": ctx.null_rows}
    rates = [cfg["fit_overlap"]] + [rate for rate in cfg["overlap_rates"] if rate != cfg["fit_overlap"]]
    for rate in rates:
        present = np.zeros(len(ctx.query_rows), dtype=bool)
        for half in ctx.presence_order:
            present[half[:round(rate * len(half))]] = True
        arrays[f"present_{round(rate * 100)}"] = present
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
    if cfg["probe_reviews"] != 3 or not 100 <= cfg["null_probes"] <= 10000:
        parser.error("Invalid review split or null probe count")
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
        result["config_sha256"] = file_sha256(config_path)
        write_json(staged / "summary.json", result)
        staged.rename(output)
    print(f"Saved {output}")


def review_orders(count, seed):
    """One fixed permutation of each labeled product's five reviews."""
    rng = np.random.default_rng([seed, 2])
    return np.stack([rng.permutation(5) for _ in range(count)])


def take_reviews(row, indices):
    if len(row["reviews"]) != 5:
        raise ValueError("Expected exactly five reviews per training query")
    return {"reviews": [row["reviews"][j] for j in indices]}
