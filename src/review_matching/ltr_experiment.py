"""Shared CLI/notebook LTR cache, OOF comparison, refit and submission pipeline."""

import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
import time
import uuid

import numpy as np
import torch

from .dense import paired_comparison
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .dense_submission import write_submission
from .encoder_data import file_sha256
from .ltr_data import CandidateCache, build_cache, digest_json, make_splits, metrics, prediction_ranks, verify_originals,require_current_cache
from .ltr_lambdamart import predict_lambdamart, train_lambdamart
from .ltr_training import predict_mlp, seed_runtime, train_head
from .paths import PROJECT_ROOT, load_project_config, project_path


def code_hashes():
    paths = sorted((PROJECT_ROOT / "src/review_matching").glob("*.py"))
    paths += sorted((PROJECT_ROOT / "scripts").glob("*ltr*.py"))
    paths += [PROJECT_ROOT / "scripts/mlp.py", PROJECT_ROOT / "scripts/lambdamart.py"]
    return {p.relative_to(PROJECT_ROOT).as_posix(): file_sha256(p) for p in paths}


def create_run(prefix, run_id=None):
    run_id = run_id or prefix + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)
    hashes = code_hashes()
    for name in hashes:
        target = output / "code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / name, target)
    versions = {}
    for name in ("numpy", "torch", "lightgbm", "scipy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    write_json(output / "runtime.json", {"python": platform.python_version(), "packages": versions,
               "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "code_sha256": hashes})
    return output


def seal(output, report):
    report["artifact_sha256"] = {p.relative_to(output).as_posix(): file_sha256(p)
        for p in sorted(output.rglob("*")) if p.is_file() and p != output / "summary.json"}
    write_json(output / "summary.json", report)


def validate_config(config):
    kinds = {v["kind"] for v in config.get("variants", {}).values()}
    if not kinds or kinds - {"lambdamart", "mlp"}:
        raise ValueError("Expected nonempty MLP/LambdaMART variants")
    if (set(config) - {"seed", "split", "bootstrap_samples", "lambdamart", "mlp", "variants"}
            or not {"seed", "split", "bootstrap_samples", "variants"}.union(kinds) <= set(config)):
        raise ValueError("Unexpected LTR suite keys")
    lam_keys = {"rounds", "patience", "truncation_level", "learning_rate", "num_leaves",
                "min_data_in_leaf", "lambda_l2", "max_bin", "feature_fraction", "cpu_threads"}
    mlp_keys = {"head", "projection_dim", "hidden_dims", "dropout", "residual_scale", "loss", "loss_cutoff",
                "temperature", "learning_rate", "weight_decay", "epochs", "patience", "warmup_fraction",
                "negatives", "hard_fraction", "effective_batch_queries", "microbatch_queries", "autotune",
                "batch_candidates", "probe_steps", "memory_limit_fraction", "resident_memory_fraction",
                "residency", "device", "precision", "cpu_threads"}
    if (("lambdamart" in config and set(config["lambdamart"]) != lam_keys)
            or ("mlp" in config and set(config["mlp"]) != mlp_keys)):
        raise ValueError("Unexpected ranker configuration keys")
    if set(config["split"]) != {"folds", "validation_fraction", "seed"} or config["bootstrap_samples"] < 1:
        raise ValueError("Invalid split/uncertainty settings")
    for name, variant in config["variants"].items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or set(variant) != {"kind", "overrides"}:
            raise ValueError("Invalid variant specification")
        kind = variant["kind"]
        if kind not in ("lambdamart", "mlp") or set(variant["overrides"]) - set(config[kind]):
            raise ValueError("Unknown ranker/override")
        settings = {**config[kind], **variant["overrides"]}
        positive = ("rounds", "patience", "truncation_level", "learning_rate", "num_leaves", "min_data_in_leaf", "max_bin", "cpu_threads") if kind == "lambdamart" else (
            "projection_dim", "loss_cutoff", "temperature", "learning_rate", "epochs", "patience", "effective_batch_queries", "microbatch_queries", "probe_steps", "cpu_threads")
        if any(not np.isfinite(settings[k]) or settings[k] <= 0 for k in positive):
            raise ValueError("Expected positive ranker settings")
        if kind == "mlp":
            if (settings["head"] not in ("features", "interaction") or settings["loss"] not in ("listwise", "lambda_ndcg")
                    or not 0 <= settings["dropout"] < 1 or not 0 <= settings["warmup_fraction"] < 1
                    or not 0 <= settings["hard_fraction"] <= 1 or settings["weight_decay"] < 0
                    or not 0 < settings["resident_memory_fraction"] < 1 or not 0 < settings["memory_limit_fraction"] < 1
                    or not settings["hidden_dims"] or any(type(x) is not int or x < 1 for x in settings["hidden_dims"])
                    or not settings["batch_candidates"] or any(type(x) is not int or x < 1 for x in settings["batch_candidates"])
                    or (settings["negatives"] is not None and (type(settings["negatives"]) is not int or settings["negatives"] < 1))):
                raise ValueError("Invalid MLP experiment settings")
        elif not 0 < settings["feature_fraction"] <= 1 or settings["lambda_l2"] < 0:
            raise ValueError("Invalid LambdaMART regularization")
    return config


def variant_config(config, name):
    variant = config["variants"][name]
    return variant["kind"], {**config[variant["kind"]], **variant["overrides"]}


def prepare(config_path, dataset="train_gold", limit=32, run_id=None):
    config = read_json(resolve(config_path))
    output = create_run("ltr_candidates", run_id)
    write_json(output / "config.json", config)
    try:
        seed_runtime(load_project_config()["seed"], config["cpu_threads"])
        build_cache(config, output, dataset, limit)
    except Exception as exc:
        write_json(output / "summary.json", {"status": "failed", "error_type": type(exc).__name__})
        raise
    return output


def evaluate_cv(cache, variants, completed, config, output):
    report = {}
    for name in variants:
        selected = sorted((r for r in completed if r["variant"] == name), key=lambda r: r["fold"])
        if not selected:
            continue
        rows, ranks, tops = [], [], []
        for record in selected:
            with np.load(output / name / f"fold_{record['fold']}" / "predictions.npz", allow_pickle=False) as arrays:
                rows.extend(arrays["queries"])
                ranks.extend(arrays["ranks"])
                tops.extend(arrays["top_indices"])
        rows, ranks, tops = np.asarray(rows), np.asarray(ranks), np.asarray(tops)
        order = rows.argsort()
        rows, ranks, tops = rows[order], ranks[order], tops[order]
        if len(np.unique(rows)) != len(rows):
            raise ValueError("Duplicated outer predictions")
        np.savez(output / (name + "_oof.npz"), queries=rows, ranks=ranks, top_indices=tops)
        report[name] = {"full_oof": len(rows) == len(cache.targets), "metrics": metrics(ranks),
                        "candidate_recall": float((cache.targets[rows] >= 0).mean()),
                        "conditional_recall@10": float((ranks[cache.targets[rows] >= 0] <= 10).mean()) if (cache.targets[rows] >= 0).any() else None,
                        "folds": selected}
        for baseline in ("dense", "bm25", "rrf"):
            reference = cache.baseline_ranks(baseline)[rows]
            report[name][baseline] = metrics(reference)
            report[name]["vs_" + baseline] = paired_comparison(ranks, reference, config["seed"], config["bootstrap_samples"])
    # All learned-model comparisons must use exactly the same outer queries.
    if "lambda_base" in report:
        with np.load(output / "lambda_base_oof.npz") as base:
            for name in report:
                if name == "lambda_base":
                    continue
                with np.load(output / (name + "_oof.npz")) as challenger:
                    if np.array_equal(challenger["queries"], base["queries"]):
                        report[name]["vs_lambda_base"] = paired_comparison(challenger["ranks"], base["ranks"], config["seed"], config["bootstrap_samples"])
    return report


def require_ranker(kind, allowed_kind):
    if allowed_kind is not None and kind != allowed_kind:
        raise ValueError(f"This entry point allows only {allowed_kind}; got {kind}")


def load_current_cache(path):
    require_current_cache(read_json(resolve(path) / "summary.json"))
    return CandidateCache(path)


def run_cv(cache_path, config_path, variants=None, folds=None, run_id=None, resume=None, allowed_kind=None):
    config = validate_config(read_json(resolve(config_path)))
    chosen = list(config["variants"]) if variants is None else list(variants)
    for name in chosen:
        require_ranker(config["variants"][name]["kind"], allowed_kind)
    cache = load_current_cache(cache_path)
    if cache.summary["dataset"] != "train_gold":
        raise ValueError("Training requires labeled train_gold cache")
    variants = list(config["variants"]) if variants is None else list(variants)
    folds = list(range(config["split"]["folds"])) if folds is None else list(folds)
    if (not variants or len(set(variants)) != len(variants) or set(variants) - set(config["variants"])
            or not folds or len(set(folds)) != len(folds) or min(folds) < 0 or max(folds) >= config["split"]["folds"]):
        raise ValueError("Invalid variant/fold selection")
    splits = make_splits(cache.gold, config["split"]["folds"], config["split"]["validation_fraction"], config["split"]["seed"])
    inputs = {"cache_summary_sha256": file_sha256(cache.path / "summary.json"), "config": config,
              "variants": variants, "folds": folds, "splits": splits, "code_sha256": code_hashes()}
    identity = digest_json(inputs)
    if resume:
        output = resolve(resume)
        report = read_json(output / "summary.json")
        if report["identity"] != identity:
            raise ValueError("Resume inputs/config/code differ; use a new run")
    else:
        output = create_run("ltr_cv", run_id)
        write_json(output / "config.json", config)
        write_json(output / "splits.json", splits)
        report = {"kind": "ltr_cv", "status": "running", "identity": identity, "inputs": inputs,
                  "cache": str(cache.path), "cache_signature": cache.summary["signature"], "completed": [],
                  "evaluation": "outer query predictions exclude their labels from ranker training/early stopping; upstream choices previously used all development labels"}
        write_json(output / "summary.json", report)
    try:
        for name in variants:
            kind, settings = variant_config(config, name)
            for fold in folds:
                directory = output / name / f"fold_{fold}"
                done = next((r for r in report["completed"] if r["variant"] == name and r["fold"] == fold), None)
                if done:
                    check_hashes(directory, done["artifact_sha256"])
                    continue
                directory.mkdir(parents=True, exist_ok=True)
                split = splits[fold]
                print(json.dumps({"stage": "fold", "variant": name, "fold": fold}), flush=True)
                if kind == "lambdamart":
                    training = train_lambdamart(cache, split["train"], split["valid"], settings, config["seed"], directory)
                    scores = predict_lambdamart(cache, split["test"], directory, settings["cpu_threads"])
                else:
                    training = train_head(cache, split["train"], split["valid"], settings, config["seed"], directory,
                                          identity + "/" + name + "/" + str(fold), resume=bool(resume))
                    scores = predict_mlp(cache, split["test"], directory, settings)
                ranks, top = prediction_ranks(cache, split["test"], scores)
                np.savez(directory / "predictions.npz", queries=np.asarray(split["test"]), ranks=ranks, top_indices=top)
                record = {"variant": name, "fold": fold, "metrics": metrics(ranks), "training": training,
                          "artifact_sha256": {p.name: file_sha256(p) for p in directory.iterdir() if p.is_file()}}
                report["completed"].append(record)
                report["results"] = evaluate_cv(cache, variants, report["completed"], config, output)
                write_json(output / "summary.json", report)
        report["status"] = "complete"
        lines = ["# LTR development comparison", "", report["evaluation"], "",
                 "| Variant | Outer queries | Full OOF | Recall@10 | MRR@10 | NDCG@10 |", "|---|---:|---|---:|---:|---:|"]
        for name, result in report["results"].items():
            m = result["metrics"]
            lines.append(f"| {name} | {m['queries']} | {result['full_oof']} | {m['recall@10']:.5f} | {m['mrr@10']:.5f} | {m['ndcg@10']:.5f} |")
        lines += ["", "Candidate misses count as failures. Inner validation selects epochs/trees by Recall@10.",
                  "Partial-fold and limited-cache results are diagnostic only. Head training freezes E5.",
                  "Paired comparisons and per-fold results are in summary.json. Kaggle scores are unmeasured.", ""]
        (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
        seal(output, report)
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        write_json(output / "summary.json", report)
        raise
    return output


def refit(cache_path, cv_run, variant, run_id=None, resume=None, allowed_kind=None):
    require_ranker(variant_config(read_json(resolve(cv_run) / "config.json"), variant)[0], allowed_kind)
    cache = load_current_cache(cache_path)
    cv = resolve(cv_run)
    selected = read_json(cv / "summary.json")
    if selected["status"] != "complete" or not selected["results"][variant]["full_oof"]:
        raise ValueError("Refit requires all outer folds for the selected variant")
    check_hashes(cv, selected["artifact_sha256"])
    if selected["inputs"]["cache_summary_sha256"] != file_sha256(cache.path / "summary.json"):
        raise ValueError("Refit cache differs from CV")
    config = read_json(cv / "config.json")
    kind, settings = variant_config(config, variant)
    records = selected["results"][variant]["folds"]
    key = "best_iteration" if kind == "lambdamart" else "best_epoch"
    budget = max(1, int(np.median([r["training"][key] for r in records])))
    identity = digest_json({"cv_sha256": file_sha256(cv / "summary.json"), "variant": variant, "code": code_hashes()})
    if resume:
        output = resolve(resume)
        report = read_json(output / "summary.json")
        if report["identity"] != identity:
            raise ValueError("Refit resume identity mismatch")
    else:
        output = create_run("ltr_refit", run_id)
        report = {"status": "running", "kind": "ltr_refit", "identity": identity, "variant": variant,
                  "ranker": kind, "settings": settings, "cache_signature": cache.summary["signature"],
                  "source_cv": str(cv), "source_cv_sha256": file_sha256(cv / "summary.json"),
                  "budget": budget, "budget_rule": "median inner-validation best iteration/epoch across outer folds",
                  "full_training_cache": cache.summary["full"], "seed": config["seed"]}
        write_json(output / "summary.json", report)
    queries = np.arange(len(cache.targets))
    try:
        if kind == "lambdamart":
            training = train_lambdamart(cache, queries, None, settings, config["seed"], output, rounds=budget)
        else:
            training = train_head(cache, queries, None, settings, config["seed"], output, identity, resume=bool(resume), epochs=budget)
        report.update(status="complete", training=training)
        seal(output, report)
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        write_json(output / "summary.json", report)
        raise
    return output


def predict(cache_path, model_run, run_id=None, allowed_kind=None):
    require_ranker(read_json(resolve(model_run) / "summary.json")["ranker"], allowed_kind)
    verify_originals()
    cache = load_current_cache(cache_path)
    folder = resolve(model_run)
    model = read_json(folder / "summary.json")
    if (cache.summary["dataset"] != "test_queries" or model["kind"] != "ltr_refit"
            or model["status"] != "complete" or model["cache_signature"] != cache.summary["signature"]):
        raise ValueError("Model/test cache provenance mismatch")
    check_hashes(folder, model["artifact_sha256"])
    current = code_hashes()
    previous = read_json(folder / "runtime.json")["code_sha256"]
    if current != previous:
        raise ValueError("Inference code differs from refit snapshot")
    settings = model["settings"]
    seed_runtime(model["seed"], settings["cpu_threads"])
    output = create_run("ltr_predictions", run_id)
    try:
        queries = np.arange(len(cache.targets))
        if model["ranker"] == "lambdamart":
            scores = predict_lambdamart(cache, queries, folder, settings["cpu_threads"])
        else:
            scores = predict_mlp(cache, queries, folder, settings)
        _, top = prediction_ranks(cache, queries, scores)
        full = cache.summary["full"] and model["full_training_cache"]
        filename = "ltr_submission.csv" if full else "test_top10_preview.csv"
        write_submission(output / filename, cache.query_ids, cache.catalog_ids, top)
        np.save(output / "top_indices.npy", top, allow_pickle=False)
        report = {"status": "complete", "kind": "ltr_predictions", "full_submission": full,
                  "rows": len(top), "csv": filename, "model_summary_sha256": file_sha256(folder / "summary.json"),
                  "cache_summary_sha256": file_sha256(cache.path / "summary.json"), "kaggle_score": None}
        seal(output, report)
    except Exception as exc:
        write_json(output / "summary.json", {"status": "failed", "error_type": type(exc).__name__})
        raise
    return output


def main(allowed_kind=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cache = sub.add_parser("prepare")
    cache.add_argument("--config", default="configs/ltr_candidates.json")
    cache.add_argument("--dataset", choices=["train_gold", "test_queries"], default="train_gold")
    size = cache.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, default=32)
    size.add_argument("--full", action="store_true")
    cache.add_argument("--run-id")
    cv = sub.add_parser("cv")
    cv.add_argument("--cache", required=True)
    defaults = {"mlp": "configs/ltr_mlp_aws.json", "lambdamart": "configs/ltr_lambdamart_local.json"}
    cv.add_argument("--config", default=defaults.get(allowed_kind, "configs/ltr_experiments.json"))
    cv.add_argument("--variants", nargs="+")
    cv.add_argument("--folds", nargs="+", type=int)
    cv.add_argument("--run-id")
    cv.add_argument("--resume")
    final = sub.add_parser("refit")
    final.add_argument("--cache", required=True)
    final.add_argument("--cv-run", required=True)
    final.add_argument("--variant", required=True)
    final.add_argument("--run-id")
    final.add_argument("--resume")
    prediction = sub.add_parser("predict")
    prediction.add_argument("--cache", required=True)
    prediction.add_argument("--model-run", required=True)
    prediction.add_argument("--run-id")
    args = parser.parse_args()
    if getattr(args, "resume", None) and args.run_id:
        parser.error("Use --resume or --run-id, not both")
    if args.command == "prepare":
        output = prepare(args.config, args.dataset, None if args.full else args.limit, args.run_id)
    elif args.command == "cv":
        output = run_cv(args.cache, args.config, args.variants, args.folds, args.run_id, args.resume, allowed_kind)
    elif args.command == "refit":
        output = refit(args.cache, args.cv_run, args.variant, args.run_id, args.resume, allowed_kind)
    else:
        output = predict(args.cache, args.model_run, args.run_id, allowed_kind)
    print("Artifacts:", output, flush=True)
