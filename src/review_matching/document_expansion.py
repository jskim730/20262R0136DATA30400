"""Run the supervised ModernBERT document-expansion experiment."""

import argparse
from copy import deepcopy
import os
from pathlib import Path

import numpy as np
import torch
import transformers

from .category_hierarchy import seed_runtime
from .contriever_maxsim_data import fingerprint
from .contriever_stage2_rrf import load_policy, save_five_review_candidates, save_test_candidates
from .dense_experiment import check_hashes, read_json, resolve
from .document_expansion_evaluation import (FUSION_METHODS, assess, dev_evidence, fitted_models, join_probe_scores,
                                             legacy_comparison,
                                             logits_for, metrics,
                                             model_inputs, paired, rank, read_scores, scenario, select,
                                             selected_scores, submissions, teacher_replacements, transition,
                                             verify_teacher_replacements)
from .document_expansion_inputs import ExpansionPairs, PairEncoder, audit_review_boundary, stream
from .document_expansion_scoring import cohort, score_all, subset, train_cohort, write_train_negatives
from .encoder_data import file_sha256
from .lora_training import run_directory
from .modernbert_candidates import Retrieval, lock_run, run_folder, save_json
from .modernbert_experiment import load_epoch, model_settings, tokenizer_files, training_run
from .modernbert_overlap_fusion import method_inputs, prepare, scenario_features
from .modernbert_ranking import gold_ranks
from .modernbert_training import amp, calibrate_microbatch, load_model, train_model
from .review_memory import verify_originals, write_submission
from .review_overlap_probe import fit_logistic, predict

ARMS = ("C", "D", "T", "C_new", "D_new", "T_new")


def config_at(path):
    path = resolve(path)
    config = read_json(path)
    config["sha256"] = file_sha256(path)
    config["base"] = read_json(resolve(config["base_config"]))
    config["probe"] = read_json(resolve(config["probe_config"]))
    config["tfidf"] = read_json(resolve(config["probe"]["tfidf_config"]))
    probabilities = np.asarray(config["query_review_probabilities"])
    if (probabilities.shape != (4,) or (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1)
            or config["probe"]["probe_reviews"] != 3 or config["probe"]["depth"] != 200):
        raise ValueError("Invalid review-count distribution or probe configuration")
    code = Path(__file__).parent
    config["code_sha256"] = {p.name: file_sha256(p) for p in sorted(code.glob("document_expansion*.py"))}
    config["code_sha256"]["modernbert_training.py"] = file_sha256(code / "modernbert_training.py")
    return config


def train(cfg, args, retrieval, output, runtime):
    base = cfg["base"]
    settings = deepcopy(base["training"])
    pilot = not args.arm.endswith("_new")
    settings.update(cfg["pilot" if pilot else "main"])
    if args.epochs:
        if pilot or args.epochs not in (2, 3):
            raise ValueError("Only the main runs allow an override to 2 or 3 epochs")
        settings["epochs"] = args.epochs
    if args.smoke:
        settings["epochs"], settings["effective_batch_queries"] = 1, 2
        settings["microbatch_queries"] = 1
    if args.microbatch_queries:
        settings["microbatch_queries"] = args.microbatch_queries
    if settings["effective_batch_queries"] % settings["microbatch_queries"]:
        raise ValueError("Microbatch size must divide the effective query batch")
    settings["precision"] = args.precision or ("float32" if args.smoke else settings["precision"])
    settings["gradient_checkpointing"] |= args.gradient_checkpointing
    amp(torch.device(args.device), settings["precision"])
    mining_run = args.mining_run or cfg["mining_run"]
    train_rows, negatives, mining_sha = retrieval.load_mining(base, resolve(mining_run), args.smoke)
    if args.limit is not None:
        if not pilot or not 1 <= args.limit <= len(train_rows):
            raise ValueError("--limit is only for the warm-start pilot")
        positions = np.sort(np.random.default_rng(base["seed"]).choice(len(train_rows), args.limit, replace=False))
        train_rows, negatives = train_rows[positions], negatives[positions]
    audit = audit_review_boundary(retrieval)
    original, cache = model_settings(base)
    spec = {**original, "max_length": cfg["smoke_length"] if args.smoke else cfg["max_length"]}
    device = torch.device(args.device)
    model, tokenizer = load_model(spec, cache, device, args.offline, settings["gradient_checkpointing"])
    initialization = {"model_revision": spec["revision"]}
    probabilities = cfg["query_review_probabilities"]
    if pilot:
        parent = args.parent_run or cfg["parent_run"]
        epoch = 1 if args.smoke else 2
        if args.smoke:
            original = {**original, "max_length": cfg["smoke_length"]}
        folder, parent_summary = training_run(base, args, retrieval, original, epoch=epoch, run=parent)
        receipt = read_json(folder / "execution.json")
        if receipt["mining_sha256"] != mining_sha:
            raise ValueError("Pilot mining cache differs from its parent")
        initialization["checkpoint_sha256"] = load_epoch(model, folder, parent_summary, epoch)
        settings["sampling_epoch_offset"] = receipt["training"].get("sampling_epoch_offset", 0) + epoch
        probabilities = [0., 1., 0., 0.]
    dates, attach = args.arm.startswith("D"), not args.arm.startswith("C")
    encoder = PairEncoder(tokenizer, retrieval.data.train, retrieval.data.catalog, retrieval.stage1["product_fields"],
                          retrieval.data.train, spec["max_length"], cfg["reference_token_limit"], dates)
    pairs = ExpansionPairs(retrieval, train_rows, negatives, encoder, probabilities, attach)
    calibration = None
    options = None
    if args.auto_microbatch:
        options = {**base["auto_microbatch"], "timed_updates": args.calibration_updates}
        if args.resume:
            settings["microbatch_queries"] = read_json(output/"execution.json")["training"]["microbatch_queries"]
        else:
            calibration = calibrate_microbatch(model, pairs, settings, options, base["seed"], device)
            settings["microbatch_queries"] = calibration["microbatch_queries"]
    receipt = {"mode": "train", "arm": args.arm, "smoke": args.smoke, "model": spec, "training": settings,
               "seed": base["seed"], "runtime": runtime, "mining_sha256": mining_sha,
               "queries": train_rows.tolist(), "retrieval": retrieval.identity, "initialization": initialization,
               "dates": dates, "attach": attach, "review_limit": cfg["reference_token_limit"],
               "probabilities": probabilities, "tokenizer_sha256": tokenizer_files(tokenizer), "audit": audit,
               "config_sha256": cfg["sha256"], "code_sha256": cfg["code_sha256"], "auto_microbatch": options}
    run_folder(output, receipt, args.resume)
    if calibration is not None:
        save_json(output/"microbatch_calibration.json", calibration)
    if not (output/"summary.json").is_file():
        train_model(model, pairs, settings, base["seed"], device, output, fingerprint(receipt), args.resume)
    else:
        result = read_json(output/"summary.json")
        if result["identity"] != fingerprint(receipt) or len(result["epochs"]) != settings["epochs"]:
            raise ValueError("Completed run differs from execution receipt")
        check_hashes(output, {row["file"]: row["sha256"] for row in result["epochs"]})


def dataset(cfg, retrieval, kind, half, smoke):
    data = cohort(cfg, retrieval, kind, smoke)
    if half == "fit":
        return subset(data, np.flatnonzero(data.fit))
    if half == "assessment":
        return subset(data, np.flatnonzero(~data.fit))
    return data


def score(cfg, args, retrieval, output, runtime):
    base = cfg["base"]
    folder = resolve(args.train_run)
    parent = read_json(folder/"execution.json")
    summary = read_json(folder/"summary.json")
    if (fingerprint(parent) != summary["identity"] or parent["retrieval"] != retrieval.identity
            or parent["smoke"] != args.smoke):
        raise ValueError("Use a completed checkpoint with matching retrieval inputs")
    arm = parent.get("arm", "B0")
    if arm == "B0" and args.kind != "five":
        raise ValueError("The original B0 has cached probe/test logits and is scored here only for five-review dev")
    encoder_file = "document_expansion_inputs.py"
    if arm != "B0" and (parent["mode"] != "train" or parent["config_sha256"] != cfg["sha256"]
                        or parent["code_sha256"][encoder_file] != cfg["code_sha256"][encoder_file]):
        raise ValueError("Scoring config or encoder differs from the document expansion checkpoint")
    checkpoint = next(entry for entry in summary["epochs"] if entry["epoch"] == args.epoch)
    check_hashes(folder, {checkpoint["file"]: checkpoint["sha256"]})
    original, cache = model_settings(base)
    tokenizer_sha = parent.get("tokenizer_sha256")
    if tokenizer_sha is None:
        other = resolve(cfg["probe_run"])
        tokenizer_sha = read_json(other/"summary.json")["tokenizer_sha256"]
    if any(parent["model"][key] != original[key] for key in ("id", "revision")):
        raise ValueError("Unpinned model")
    is_train = args.kind == "train"
    if is_train:
        data, mining_sha = train_cohort(cfg, retrieval, args.smoke, args.mining_run)
        if parent["mining_sha256"] != mining_sha:
            raise ValueError("Training scoring requires the checkpoint's original mining cache")
    else:
        data = dataset(cfg, retrieval, args.kind, args.half, args.smoke)
    settings = {**cfg["scoring"], "precision": args.precision or cfg["scoring"]["precision"]}
    if args.batch_size:
        settings["batch_size"] = args.batch_size
    devices = [f"cuda:{i}" for i in args.score_gpus] if args.score_gpus else [args.device]
    receipt = {"mode": "score", "kind": args.kind, "half": args.half, "arm": arm, "epoch": args.epoch,
               "smoke": args.smoke, "retrieval": retrieval.identity, "source": data.source,
               "settings": settings, "runtime": runtime, "devices": devices, "checkpoint_sha256": checkpoint["sha256"],
               "full_review": args.full_review, "controls": args.controls, "tokenizer_sha256": tokenizer_sha,
               "config_sha256": cfg["sha256"], "code_sha256": cfg["code_sha256"]}
    if is_train:
        receipt.update(mining_sha256=mining_sha, attach=False)
    replacement = None
    if args.clean_teacher_source_run:
        saved, source, report = read_scores(args.clean_teacher_source_run, cfg, data, "test", "all", retrieval)
        if (arm != "D_new" or not parent["attach"] or source.get("teacher_cleaning")
                or source["arm"] != arm or source["epoch"] != args.epoch or source["smoke"] != args.smoke
                or source["checkpoint_sha256"] != checkpoint["sha256"] or source["tokenizer_sha256"] != tokenizer_sha
                or source["code_sha256"][encoder_file] != cfg["code_sha256"][encoder_file]
                or source["full_review"] or source["controls"] or source["settings"]["precision"] != "float32"
                or report["identity"] != fingerprint(source)):
            raise ValueError("Teacher cleaning requires the completed original D_new score run")
        mask, cleaning = teacher_replacements(data.rows, retrieval, report)
        if report["pairs"] != data.rows.size + 2 * np.isin(data.rows, retrieval.gold).sum():
            raise ValueError("The original teacher must use three bundles for all labeled candidates")
        receipt["teacher_cleaning"] = cleaning
        replacement = saved["scores"], mask
    run_folder(output, receipt, args.resume)
    if (output/"summary.json").is_file():
        scores, _, report = read_scores(output, cfg, data, args.kind, args.half, retrieval)
        if replacement is not None:
            verify_teacher_replacements(saved, scores, mask, cleaning, receipt, report)
        return
    wrong_owners = None
    if args.controls:
        keep = np.r_[retrieval.train, data.indices[data.present[str(cfg["probe"]["fit_overlap"])]]]
        perm = stream(base["seed"], 0, 0, 5).permutation(keep)
        wrong_owners = np.full(len(retrieval.gold), -1, dtype=np.int32)
        wrong_owners[perm] = np.roll(perm, 1)
    job = {**receipt, "identity": fingerprint(receipt), "weight_sha": checkpoint["sha256"],
           "tokenizer_sha": tokenizer_sha, "train_path": folder, "train_summary": summary, "offline": args.offline,
           "attach": not is_train and replacement is None and parent.get("attach", False),
           "review_limit": parent.get("review_limit", cfg["reference_token_limit"]),
           "dates": parent.get("dates", False), "spec": parent["model"], "cache": cache,
           "probe_seed": cfg["probe"]["seed"], "seed": base["seed"], "threads": max(1, args.cpu_threads//len(devices)),
           "transition_margin": cfg["transition_margin"], "wrong_owners": wrong_owners}
    report = score_all(job, data, retrieval, output, devices, replacement)
    hashes = {"scores.npz": file_sha256(output/"scores.npz")}
    if is_train:
        negative_path = output/"hard_negatives.npz"
        report.update(write_train_negatives(output/"scores.npz", negative_path))
        hashes[negative_path.name] = file_sha256(negative_path)
    save_json(output/"summary.json", {**report, "identity": fingerprint(receipt), "artifact_sha256": hashes})


def run_map(values):
    pairs = [value.split("=", 1) for value in values]
    if any(len(pair) != 2 for pair in pairs) or len(dict(pairs)) != len(pairs):
        raise ValueError("Pass each scoring run as ARM=PATH once")
    return dict(pairs)


def five_review(cfg, args, retrieval, fit, selection):
    data = dataset(cfg, retrieval, "five", "all", args.smoke)
    paths = run_map(args.five_run)
    scores = selected_scores(cfg, retrieval, data, "five", "all", selection, paths, required=False)
    if "B0" in paths:
        values, receipt, _ = read_scores(paths["B0"], cfg, data, "five", "all", retrieval)
        baseline_sha = read_json(resolve(cfg["probe_run"])/"summary.json")["checkpoint_sha256"]
        if receipt["arm"] != "B0" or receipt["checkpoint_sha256"] != baseline_sha:
            raise ValueError("Five-review B0 uses a different epoch 2 checkpoint")
        scores["B0"] = values
    required = {"B0", "D_new"}
    if selection.get("comparison_mode") != "d_only":
        required.add("C_new")
    if missing := required - scores.keys():
        raise ValueError(f"Missing aligned five-review scores for {', '.join(sorted(missing))}")
    fits = fitted_models(cfg, retrieval, fit, selection)
    gold, positions = retrieval.gold[data.indices], np.arange(len(data.rows))
    view = scenario(retrieval, data, dev_evidence(cfg, retrieval, data, "five"), positions, None)
    ranks, top10 = {}, {}
    for arm, values in scores.items():
        fit, temperature, method = fits[arm]
        variants = {"": values["scores"]}
        if len(values.get("full_query", ())):
            variants["_full"] = logits_for(values, variant="full")
        for suffix, logits in variants.items():
            name = arm + suffix
            pure, _ = rank(data.rows, logits)
            rows, features, _ = model_inputs(cfg, data, {"scores": logits}, positions, view, method, temperature)
            fused = predict(features, rows, fit)
            ranks[name], ranks[f"{name}_pure"] = gold_ranks(fused, gold), gold_ranks(pure, gold)
            top10[name] = fused
    absent = np.zeros(len(gold), dtype=bool)
    comparisons = {f"{a}_vs_{b}": paired(cfg, ranks[a], ranks[b], absent)
                   for a, b in (("D_new", "B0"), ("D_new", "C_new"), ("D_new_pure", "B0_pure"),
                                ("D_new_pure", "C_new_pure"), ("D_new_full", "D_new"))
                   if a in ranks and b in ranks}
    promotions = {}
    for name, rows in top10.items():
        newly_entered = ~(rows[:, :, None] == top10["B0"][:, None, :]).any(axis=2)
        with_reference = view[0][rows]
        promotions[name] = {"top10_share": float(with_reference.mean()),
                            "new_entries": int((newly_entered & with_reference).sum()),
                            "query_rate": float((newly_entered & with_reference).any(axis=1).mean())}
    return {"metrics": {k: metrics(v, absent) for k, v in ranks.items()}, "comparisons": comparisons,
            "candidate_recall": float((data.rows == gold[:, None]).any(axis=1).mean()),
            "reference_item_top10": promotions}


def legacy(cfg):
    ctx = prepare(cfg["probe"], cfg["probe_run"])
    present, _, rows, features, _ = scenario_features(ctx, cfg["probe"], cfg["probe"]["fit_overlap"])
    mask = slice(ctx.nfit, None)
    report = {"B0": metrics(gold_ranks(ctx.pool[mask], ctx.qgold[mask]), present[mask])}
    for method in ("ce_time", "ce_text_time"):
        items, inputs = method_inputs(method, rows, features, ctx.pool.shape[1])
        fit = fit_logistic(inputs[:ctx.nfit], items[:ctx.nfit], ctx.qgold[:ctx.nfit], cfg["probe"]["logistic_l2"])
        report[method] = metrics(gold_ranks(predict(inputs[mask], items[mask], fit), ctx.qgold[mask]), present[mask])
    expected = read_json(resolve(cfg["fusion_run"]) / "summary.json")
    old = expected["scenarios"][str(cfg["probe"]["fit_overlap"])]["methods"]
    for method, value in report.items():
        reference = (expected["base_assessment_recall_at_10"] if method == "B0" else
                     old[method]["vs_pure_ce"]["overall"]["after"])
        if value["overall"]["recall@10"] != reference:
            raise ValueError("Historical baseline changed")
    return report


def submit_raw(cfg, args, retrieval, output):
    test = cohort(cfg, retrieval, "test", args.smoke)
    scores, receipt, _ = read_scores(args.test_run, cfg, test, "test", "all", retrieval)
    if (args.arm and receipt["arm"] != args.arm) or (args.epoch and receipt["epoch"] != args.epoch):
        raise ValueError("Test scores use a different model or epoch")
    if args.full_review and not len(scores["full_query"]):
        raise ValueError("The requested full-review score variant is absent")
    logits = logits_for(scores, variant="full") if args.full_review else scores["scores"]
    ranked, _ = rank(test.rows, logits)
    data = retrieval.data
    path = output / ("raw_preview.csv" if args.smoke else "raw.csv")
    temporary = path.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    validation = write_submission(temporary, [data.query_ids[i] for i in test.indices], data.catalog_ids, ranked[:, :10])
    temporary.replace(path)
    return {"arm": receipt["arm"], "epoch": receipt["epoch"], "checkpoint_sha256": receipt["checkpoint_sha256"],
            "candidate_source": test.source, "stage2_rrf": cfg.get("stage2_rrf"), "validation": validation,
            "artifact_sha256": {path.name: file_sha256(path)}}


def evaluate(cfg, args, retrieval, output):
    fit = dataset(cfg, retrieval, "probe", "fit", args.smoke)
    if args.mode == "select":
        result = select(cfg, retrieval, fit, args.fit_run, d_only=args.d_only)
        if "stage2_rrf" in cfg:
            result["stage2_rrf"] = cfg["stage2_rrf"]
        return result
    if args.mode == "assess":
        selection_path = resolve(args.selection)
        selection = read_json(selection_path/"summary.json")
        if selection.get("stage2_rrf") != cfg.get("stage2_rrf"):
            raise ValueError("Selection used a different RRF candidate policy")
        confirm = dataset(cfg, retrieval, "probe", "assessment", args.smoke)
        five = five_review(cfg, args, retrieval, fit, selection)
        report = assess(cfg, retrieval, fit, confirm, selection, run_map(args.assessment_run), five)
        if "stage2_rrf" in cfg:
            report["stage2_rrf"] = cfg["stage2_rrf"]
        else:
            dev = cohort(cfg, retrieval, "probe", args.smoke)
            chosen = selection["selected_fused"]["D_new"]
            first = read_scores(chosen["run"], cfg, fit, "probe", "fit", retrieval)[0]
            second = read_scores(run_map(args.assessment_run)["D_new"], cfg, confirm, "probe", "assessment", retrieval)[0]
            report["legacy_bank_D_new_vs_ce_text_time"] = legacy_comparison(
                cfg, retrieval, dev, join_probe_scores(first, second, dev.rows), report["temperatures"]["D_new"])
        report["selection_sha256"] = file_sha256(selection_path/"summary.json")
        report["assessment_runs"] = run_map(args.assessment_run)
        return report
    if args.mode == "submit":
        selection = read_json(resolve(args.selection)/"summary.json")
        evaluation = read_json(resolve(args.assessment)/"summary.json")
        policy = cfg.get("stage2_rrf")
        if selection.get("stage2_rrf") != policy or evaluation.get("stage2_rrf") != policy:
            raise ValueError("Selection and assessment must use the same RRF policy as submission")
        if (file_sha256(resolve(args.selection)/"summary.json") != evaluation["selection_sha256"]
                or evaluation["status"] not in ("pass", "inconclusive")):
            raise ValueError("Submission requires a matching assessment permitting test comparison")
        arm = args.arm or "D_new"
        entry = selection["selected_fused"][arm]
        if args.epoch is not None and entry["epoch"] != args.epoch:
            raise ValueError("Selected checkpoint is from a different epoch")
        dev = cohort(cfg, retrieval, "probe", args.smoke)
        confirm = dataset(cfg, retrieval, "probe", "assessment", args.smoke)
        first = selected_scores(cfg, retrieval, fit, "probe", "fit", selection,
                                {arm: entry["run"]}, required=False)[arm]
        second = selected_scores(cfg, retrieval, confirm, "probe", "assessment", selection,
                                 {arm: evaluation["assessment_runs"][arm]}, required=False)[arm]
        dev_scores = join_probe_scores(first, second, dev.rows)
        test = cohort(cfg, retrieval, "test", args.smoke)
        values, receipt, _ = read_scores(args.test_run, cfg, test, "test", "all", retrieval)
        if (receipt["arm"] != arm or receipt["epoch"] != entry["epoch"]
                or receipt["checkpoint_sha256"] != entry["checkpoint_sha256"]):
            raise ValueError("Test scores use a different checkpoint")
        report = submissions(cfg, retrieval, dev, dev_scores, test, values, output, args.full_review,
                             getattr(args, "fusion_method", None))
        report["arm"], report["checkpoint_sha256"] = arm, receipt["checkpoint_sha256"]
        if policy is not None:
            report["stage2_rrf"] = policy
        if arm.startswith(("D", "T")):
            report["transition"] = (
                {"status": "unavailable", "reason": "No aligned baseline logits for Stage 2 test candidates"}
                if test.baseline is None else transition(cfg, retrieval, confirm, second, test, values)
            )
        return report
    return legacy(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "score", "select", "assess", "submit", "submit-raw", "legacy",
                                         "prepare-stage2-five", "prepare-stage2-test"))
    parser.add_argument("--config", default="configs/modernbert_document_expansion.json")
    parser.add_argument("--stage2-rrf-config", default="configs/contriever_stage2_rrf.json")
    parser.add_argument("--stage2-probe-run", help="Completed epoch 2 probe score run with Stage 2 RRF candidates")
    parser.add_argument("--stage2-five-run", help="Five-review snapshot from prepare-stage2-five")
    parser.add_argument("--stage2-test-run", help="Test candidate snapshot from prepare-stage2-test")
    parser.add_argument("--test-source-run", help="Completed Contriever hybrid test run with all search caches")
    parser.add_argument("--clean-teacher-source-run",
                        help="Original Stage 2 D_new test run; rescore only pairs with dev references")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--train-run")
    parser.add_argument("--mining-run")
    parser.add_argument("--parent-run")
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--kind", choices=("probe", "five", "test", "train"), default="probe")
    parser.add_argument("--archived-test-baseline-csv",
                        help="Verify an archived test candidate export against its original epoch-2 submission")
    parser.add_argument("--half", choices=("fit", "assessment", "all"), default="all")
    parser.add_argument("--full-review", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--fit-run", action="append", default=[])
    parser.add_argument("--d-only", action="store_true",
                        help="Select D_new against the epoch 2 baseline before training the matched C_new control")
    parser.add_argument("--selection")
    parser.add_argument("--assessment")
    parser.add_argument("--assessment-run", action="append", default=[])
    parser.add_argument("--five-run", action="append", default=[])
    parser.add_argument("--test-run")
    parser.add_argument("--fusion-method", choices=FUSION_METHODS,
                        help="Submission fusion features; ce_text_time_rrf needs Stage 2 RRF candidates")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--score-gpus", nargs="+", type=int)
    parser.add_argument("--precision", choices=("float32", "bfloat16"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--cpu-threads", default=4, type=int)
    micro = parser.add_mutually_exclusive_group()
    micro.add_argument("--auto-microbatch", action="store_true")
    micro.add_argument("--microbatch-queries", type=int)
    parser.add_argument("--calibration-updates", type=int, default=2)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    required = {"train": ["arm"], "score": ["train_run", "epoch"], "select": ["fit_run"],
                "assess": ["selection", "assessment_run", "five_run"],
                "submit": ["selection", "assessment", "test_run"], "submit-raw": ["test_run"],
                "prepare-stage2-test": ["test_source_run"]}
    for key in required.get(args.mode, []):
        if not getattr(args, key):
            parser.error(f"{args.mode} requires --{key.replace('_', '-')}")
    if args.d_only and args.mode != "select":
        parser.error("--d-only is an option for select. Assessment reads the comparison mode from its selection.")
    if bool(args.stage2_probe_run) != bool(args.stage2_five_run):
        parser.error("Provide both --stage2-probe-run and --stage2-five-run")
    if args.stage2_probe_run and (args.mode not in ("score", "select", "assess", "submit")
                                  or args.kind in ("test", "train")):
        parser.error("Stage 2 dev candidates apply to dev scoring, selection, assessment and submission")
    test_scoring = args.mode == "score" and args.kind == "test"
    if args.stage2_test_run and not (args.mode in ("submit", "submit-raw") or test_scoring):
        parser.error("Stage 2 test candidates are for test scoring and submission")
    if args.mode == "submit" and bool(args.stage2_probe_run) != bool(args.stage2_test_run):
        parser.error("Stage 2 submission requires both Stage 2 dev and test candidates")
    if args.fusion_method and args.mode != "submit":
        parser.error("--fusion-method is for submit")
    if args.fusion_method == "ce_text_time_rrf" and not args.stage2_test_run:
        parser.error("The RRF-rank feature needs Stage 2 dev and test candidates")
    if args.test_source_run and args.mode != "prepare-stage2-test":
        parser.error("--test-source-run is for prepare-stage2-test")
    if args.clean_teacher_source_run and (not test_scoring or not args.stage2_test_run or args.full_review):
        parser.error("Teacher cleaning requires score --kind test with Stage 2 candidates and no full-review variant")
    if args.archived_test_baseline_csv and not (args.mode in ("submit", "submit-raw") or test_scoring):
        parser.error("Archived baseline verification is for test scoring and submission")
    if args.stage2_test_run and args.archived_test_baseline_csv:
        parser.error("Choose a Stage 2 test snapshot or an archived Stage 1 test run")
    if any(value is not None and value < 1 for value in (args.epoch, args.epochs, args.limit, args.batch_size,
                                                         args.cpu_threads, args.microbatch_queries, args.calibration_updates)):
        parser.error("Epochs, limits, batch sizes and threads must be positive")
    if args.half != "all" and args.kind != "probe":
        parser.error("Only probes have fit and assessment halves")
    if args.kind == "train" and (args.mode != "score" or args.full_review
                                  or args.precision not in (None, "float32")):
        parser.error("Training pairs require score --kind train in float32 with no review attachment")
    if args.controls and (args.mode, args.kind, args.half) != ("score", "probe", "fit"):
        parser.error("--controls requires score --kind probe --half fit")
    if args.full_review and args.mode == "score" and args.kind == "probe":
        parser.error("Five-reference scoring is for five-review dev or test")
    if args.resume and args.mode not in ("train", "score", "select", "assess", "submit-raw", "prepare-stage2-test"):
        parser.error("Resume is for training, scoring, selection, assessment, Stage 2 test preparation or raw CSV export")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Select an available CPU or CUDA device")
    if args.score_gpus and (args.mode != "score" or len(set(args.score_gpus)) != len(args.score_gpus)
                            or min(args.score_gpus) < 0 or max(args.score_gpus) >= torch.cuda.device_count()):
        parser.error("--score-gpus requires distinct visible CUDA indices")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if args.offline:
        import huggingface_hub.constants
        huggingface_hub.constants.HF_HUB_OFFLINE = True
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    cfg = config_at(args.config)
    if (args.kind == "train" or args.clean_teacher_source_run) and (
            args.precision or cfg["scoring"]["precision"]) != "float32":
        parser.error("Training pair and cleaned teacher scores must use float32")
    if args.stage2_probe_run or args.stage2_test_run or args.mode in ("prepare-stage2-five", "prepare-stage2-test"):
        cfg["stage2_rrf"] = load_policy(args.stage2_rrf_config)
    if args.stage2_probe_run:
        cfg["stage2_probe_run"], cfg["stage2_five_run"] = args.stage2_probe_run, args.stage2_five_run
    if args.stage2_test_run:
        cfg["stage2_test_run"] = args.stage2_test_run
    if args.archived_test_baseline_csv:
        cfg["archived_test_baseline_csv"] = args.archived_test_baseline_csv
    runtime = {"torch": str(torch.__version__), "transformers": transformers.__version__, "device": str(device),
               "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
               "cuda": torch.version.cuda, "threads": args.cpu_threads,
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES") if args.score_gpus else None,
               "score_device_names": [torch.cuda.get_device_name(i) for i in args.score_gpus or []]}
    seed_runtime(cfg["base"]["seed"], args.cpu_threads)
    verify_originals()
    retrieval = Retrieval(cfg["base"])
    output = run_directory(args.run_id)
    with lock_run(output):
        if args.mode == "train":
            train(cfg, args, retrieval, output, runtime)
        elif args.mode == "score":
            score(cfg, args, retrieval, output, runtime)
        else:
            receipt = {"mode": args.mode, "args": {**vars(args), "resume": False}, "retrieval": retrieval.identity,
                       "config_sha256": cfg["sha256"], "code_sha256": cfg["code_sha256"]}
            run_folder(output, receipt, args.resume)
            if args.mode == "prepare-stage2-five":
                save_five_review_candidates(output, retrieval, cfg["probe"]["depth"], cfg["stage2_rrf"])
            elif args.mode == "prepare-stage2-test":
                save_test_candidates(output, retrieval, cfg["probe"]["depth"], cfg["stage2_rrf"], args.test_source_run)
            elif args.mode == "submit-raw":
                save_json(output/"summary.json", submit_raw(cfg, args, retrieval, output))
            else:
                save_json(output/"summary.json", evaluate(cfg, args, retrieval, output))
    print(output)
