"""Continue D_new for one epoch with its own hard negatives (R2), optionally on train+dev (R2_FULL)."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import transformers

from ..common.io import check_hashes, file_sha256, fingerprint, read_json, resolve, verify_originals
from ..common.runs import lock_run, run_directory, run_folder, seed_runtime
from .candidates import Retrieval
from .continuation_pairs import ContinuationPairs
from .expansion import config_at
from .expansion_evaluation import read_scores
from .expansion_inputs import audit_review_boundary, PairEncoder
from .expansion_scoring import train_cohort
from .modernbert import load_epoch, model_settings, tokenizer_files
from .training import amp, array_digest, load_model, train_model


ARMS = ("R2", "R2_FULL")


HARD_NEGATIVES = 10


def parent_checkpoint(options, cfg, retrieval, spec, train, mining_sha):
    folder = resolve(options["parent_run"])
    receipt, summary = (read_json(folder / name) for name in ("execution.json", "summary.json"))
    epoch = options["parent_epoch"]
    expected = {
        "mode": "train", "arm": "D_new", "smoke": False, "model": spec,
        "retrieval": retrieval.identity, "mining_sha256": mining_sha, "queries": train.tolist(),
        "config_sha256": cfg["sha256"], "seed": cfg["base"]["seed"],
        "dates": True, "attach": True, "review_limit": cfg["reference_token_limit"],
        "probabilities": cfg["query_review_probabilities"],
    }
    if (any(receipt.get(key) != value for key, value in expected.items())
            or summary["identity"] != fingerprint(receipt)
            or receipt["training"]["epochs"] != epoch
            or [row["epoch"] for row in summary["epochs"]] != list(range(1, epoch + 1))):
        raise ValueError("Use the completed D_new parent with the original data and pair encoder")
    checkpoint = summary["epochs"][-1]
    if checkpoint["file"] != f"epoch_{epoch:02d}.pt" or checkpoint["sha256"] != options["parent_sha256"]:
        raise ValueError("D_new parent checkpoint differs from the registered SHA-256")
    check_hashes(folder, {checkpoint["file"]: checkpoint["sha256"]})
    return folder, receipt, summary


def parent_scores(path, cfg, cohort, retrieval, options, parent, kind):
    scores, receipt, summary = read_scores(path, cfg, cohort, kind, "all", retrieval)
    if (receipt["arm"] != "D_new" or receipt["epoch"] != options["parent_epoch"] or receipt["smoke"]
            or receipt["checkpoint_sha256"] != options["parent_sha256"]
            or receipt["tokenizer_sha256"] != parent["tokenizer_sha256"]
            or receipt["settings"]["precision"] != "float32"
            or receipt["full_review"] or receipt["controls"]
            or summary["identity"] != fingerprint(receipt)):
        raise ValueError(f"{kind} scores must come from the completed D_new parent")
    return scores, receipt, summary


def train_negatives(options, cfg, retrieval, parent):
    path = resolve(options["train_score_run"])
    cohort, mining_sha = train_cohort(cfg, retrieval, False, options["mining_run"])
    scores, receipt, summary = parent_scores(path, cfg, cohort, retrieval, options, parent, "train")
    with np.load(path / "hard_negatives.npz", allow_pickle=False) as saved:
        hard = saved["rows"]
        order = np.argsort(-scores["scores"][:, 1:], axis=1, kind="stable")[:, :10]
        expected = np.take_along_axis(cohort.rows[:, 1:], order, axis=1)
        if (receipt["mining_sha256"] != mining_sha or hard.dtype.kind not in "iu"
                or not np.array_equal(saved["query_rows"], cohort.indices) or not np.array_equal(hard, expected)):
            raise ValueError("TITAN hard negatives differ from the mining rows or score order")
    return hard, {"train_score_identity": summary["identity"], **summary["artifact_sha256"]}


def dev_negatives(options, retrieval, width, last):
    """Stage 1 RRF dev candidates (the mining policy) with the own gold removed, padded with -1.

    The snapshot stops at 200, so a dev query whose gold is retrieved has 199 negatives and the
    101-200 bucket draws from 99 items; the 201-500 fallback is never needed for one draw.
    """
    full = options["full_data"]
    rows, provenance = retrieval.load_development_rrf(resolve(full["dev_candidate_run"]), full["dev_candidate_depth"])
    gold = retrieval.gold[retrieval.valid]
    negatives = np.full((len(rows), width), -1, dtype=np.int32)
    for i, (row, own) in enumerate(zip(rows, gold, strict=True)):
        kept = row[row != own]
        negatives[i, :len(kept)] = kept
    if rows.shape[1] < last or (negatives[:, :last - 1] < 0).any():
        raise ValueError("A dev query has too few RRF negatives for the training buckets")
    return negatives, {"dev_candidates": provenance,
                       "dev_gold_in_candidates": int((rows == gold[:, None]).any(axis=1).sum())}


def top_wrong(rows, scores, gold, depth):
    """Highest-scoring wrong items among each row's first `depth` non-gold candidates (train used 50)."""
    hard = np.empty((len(rows), HARD_NEGATIVES), dtype=np.int32)
    for i, (row, values, own) in enumerate(zip(rows, scores, gold, strict=True)):
        pool = np.flatnonzero(row != own)[:depth]
        hard[i] = row[pool[np.argsort(-values[pool], kind="stable")[:HARD_NEGATIVES]]]
    return hard


def dev_hard_negatives(options, cfg, retrieval, parent):
    """Top D_new wrong answers among the first non-gold Stage 2 RRF candidates of each dev query."""
    full = options["full_data"]
    folder = resolve(full["dev_score_run"])
    receipt, summary = (read_json(folder / name) for name in ("execution.json", "summary.json"))
    if (receipt["mode"] != "score" or receipt["kind"] != "five" or receipt["half"] != "all"
            or receipt["arm"] != "D_new" or receipt["epoch"] != options["parent_epoch"] or receipt["smoke"]
            or receipt["checkpoint_sha256"] != options["parent_sha256"]
            or receipt["tokenizer_sha256"] != parent["tokenizer_sha256"]
            or receipt["retrieval"] != retrieval.identity or receipt["config_sha256"] != cfg["sha256"]
            or receipt["settings"]["precision"] != "float32" or receipt["full_review"] or receipt["controls"]
            or summary["identity"] != fingerprint(receipt)
            or summary["artifact_sha256"]["scores.npz"] != full["dev_score_sha256"]):
        raise ValueError("Dev hard negatives must come from the registered D_new five-review scores")
    check_hashes(folder, {"scores.npz": full["dev_score_sha256"]})
    snapshot, provenance = retrieval.load_development_rrf(resolve(full["dev_score_candidates"]), 200)
    position = {int(q): i for i, q in enumerate(retrieval.valid)}
    with np.load(folder / "scores.npz", allow_pickle=False) as saved:
        rows, scores, queries = saved["rows"], saved["scores"], saved["query_rows"]
    if sorted(map(int, queries)) != sorted(position) or not np.isfinite(scores).all():
        raise ValueError("Dev scores do not cover the pinned dev split")
    order = np.argsort([position[int(q)] for q in queries], kind="stable")
    rows, scores = rows[order], scores[order]
    if not np.array_equal(rows, snapshot):
        raise ValueError("Dev scores differ from the Stage 2 five-review candidate snapshot")
    depth = full["hard_pool_depth"]
    hard = top_wrong(rows, scores, retrieval.gold[retrieval.valid], depth)
    return hard, {"dev_score_identity": summary["identity"], "dev_score_sha256": full["dev_score_sha256"],
                  "dev_score_candidates": provenance, "hard_pool_depth": depth,
                  "dev_hard_negatives_sha256": array_digest(hard)}


def full_data(options, cfg, retrieval, parent, train, negatives, hard, settings):
    """Append the 2,000 dev queries to the R2 training groups."""
    extra, candidates = dev_negatives(options, retrieval, negatives.shape[1], settings["negative_buckets"][-1][1])
    extra_hard, scores = dev_hard_negatives(options, cfg, retrieval, parent)
    rows = np.r_[train, retrieval.valid]
    updates = math.ceil(len(rows) / settings["effective_batch_queries"])
    if (np.intersect1d(train, retrieval.valid).size or len(rows) != options["full_data"]["queries"]
            or updates != options["full_data"]["updates"] or hard.shape[1] != extra_hard.shape[1]):
        raise ValueError("Full-data groups differ from the pre-registered 20,000 queries and update count")
    return rows, np.r_[negatives, extra], np.r_[hard, extra_hard], {**candidates, **scores, "updates": updates}


def group_plan(arm, options, retrieval, settings, train, smoke):
    active = np.arange(len(train))
    if smoke and arm == "R2_FULL":
        # Exercise both training-split and dev groups; dev positions follow the 18,000 training rows.
        half = settings["effective_batch_queries"] * options["smoke_updates"] // 2
        split = len(train) - len(retrieval.valid)
        active = np.r_[np.arange(half), split + np.arange(half)]
    elif smoke:
        active = active[:settings["effective_batch_queries"] * options["smoke_updates"]]
    return active, {"groups": len(active), "pairs": len(active) * settings["group_size"],
                    "active_slots_sha256": array_digest(active)}


def check_training(settings, plan, result, output, receipt):
    if (result["identity"] != fingerprint(receipt)
            or result["steps"] != math.ceil(plan["groups"] / settings["effective_batch_queries"])
            or len(result["epochs"]) != 1):
        raise ValueError("Training summary differs from the experiment plan")
    row = result["epochs"][0]
    groups = row["input_profile"]["groups_k_m"]
    if (row["epoch"] != 1 or row["file"] != "epoch_01.pt"
            or row["positives"] + row["negatives"] != plan["pairs"] or sum(groups.values()) != plan["groups"]):
        raise ValueError("Recorded training groups differ from the experiment plan")
    check_hashes(output, {row["file"]: row["sha256"]})


def run(args):
    path = resolve(args.config)
    options = read_json(path)
    options.update({key: getattr(args, key) for key in ("train_score_run", "parent_run", "mining_run")
                    if getattr(args, key)})
    cfg = config_at(options["expansion_config"])
    originals = verify_originals()
    seed = cfg["base"]["seed"]
    retrieval = Retrieval(cfg["base"])
    train, negatives, mining_sha = retrieval.load_mining(cfg["base"], resolve(options["mining_run"]), False)
    if len(train) != options["train_queries"] or not np.array_equal(train, retrieval.train):
        raise ValueError("Continuation requires the complete training split")
    original, cache = model_settings(cfg["base"])
    spec = {**original, "max_length": cfg["max_length"]}
    parent_path, parent, parent_summary = parent_checkpoint(options, cfg, retrieval, spec, train, mining_sha)
    settings = {**cfg["base"]["training"], **options["training"]}
    settings["sampling_epoch_offset"] = parent["training"].get("sampling_epoch_offset", 0) + options["parent_epoch"]
    if (settings["epochs"] != 1 or settings["effective_batch_queries"] % settings["microbatch_queries"]
            or any(settings[key] != parent["training"][key] for key in (
                "group_size", "effective_batch_queries", "negative_buckets", "deep_fallback", "precision",
                "weight_decay", "warmup_fraction", "gradient_checkpointing"))
            or settings["negative_buckets"][-1][1] > negatives.shape[1]):
        raise ValueError("Invalid matched continuation settings")
    hard, train_sources = train_negatives(options, cfg, retrieval, parent)
    sources = {"titan_train": train_sources}
    references = None
    if args.arm == "R2_FULL":
        if "full_data" not in options:
            raise ValueError("R2_FULL needs the full_data block (configs/dnew_continuation_full.json)")
        train, negatives, hard, sources["full_data"] = full_data(
            options, cfg, retrieval, parent, train, negatives, hard, settings)
        references = train
    active, plan = group_plan(args.arm, options, retrieval, settings, train, args.smoke)
    audit = audit_review_boundary(retrieval)
    if args.preflight:
        print(json.dumps({"arm": args.arm, "verified_originals": originals, "audit": audit,
                          "parent_sha256": options["parent_sha256"], "mining_sha256": mining_sha,
                          "sources": sources, "plan": plan},
                         ensure_ascii=False))
        return
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Continuation training requires CUDA; use --preflight for input validation on CPU")
    torch.cuda.set_device(device)
    amp(device, settings["precision"])
    seed_runtime(seed, args.cpu_threads)
    runtime = {"torch": str(torch.__version__), "transformers": transformers.__version__, "device": str(device),
               "device_name": torch.cuda.get_device_name(device), "cuda": torch.version.cuda,
               "threads": args.cpu_threads, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    code = Path(__file__).parent
    code_sha = {**cfg["code_sha256"], **{p.name: file_sha256(p) for p in code.glob("continuation*.py")}}
    receipt = {"mode": "train", "arm": args.arm, "smoke": args.smoke, "model": spec, "training": settings,
               "seed": seed, "runtime": runtime, "mining_sha256": mining_sha, "queries": train.tolist(),
               "retrieval": retrieval.identity,
               "initialization": {"checkpoint_sha256": options["parent_sha256"], "identity": parent_summary["identity"],
                                  "epoch": options["parent_epoch"]},
               "dates": True, "attach": True, "review_limit": cfg["reference_token_limit"],
               "probabilities": cfg["query_review_probabilities"], "tokenizer_sha256": parent["tokenizer_sha256"],
               "pad_to_limit": args.smoke,
               "reference_bank": "train_and_dev" if references is not None else "train_split",
               "audit": audit, "sources": sources, "plan": plan,
               "config_sha256": cfg["sha256"], "continuation_config_sha256": file_sha256(path), "code_sha256": code_sha}
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    output = run_directory(args.run_id)
    with lock_run(output):
        if args.resume:
            run_folder(output, receipt, True)
        if not (output / "summary.json").is_file() or not args.resume:
            model, tokenizer = load_model(spec, cache, device, args.offline, settings["gradient_checkpointing"])
            if tokenizer_files(tokenizer) != parent["tokenizer_sha256"]:
                raise ValueError("Tokenizer files differ from the parent checkpoint")
            load_epoch(model, parent_path, parent_summary, options["parent_epoch"])
            data = retrieval.data
            encoder = PairEncoder(tokenizer, data.train, data.catalog, retrieval.stage1["product_fields"], data.train,
                                  spec["max_length"], cfg["reference_token_limit"], True)
            pairs = ContinuationPairs(retrieval, train, negatives, encoder, cfg["query_review_probabilities"], hard,
                                      pad_to_limit=args.smoke, reference_rows=references, active=active)
            if not args.resume:
                run_folder(output, receipt, False)
            train_model(model, pairs, settings, seed, device, output, fingerprint(receipt), args.resume)
        check_training(settings, plan, read_json(output / "summary.json"), output, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dnew_continuation.json")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--parent-run")
    parser.add_argument("--mining-run")
    parser.add_argument("--train-score-run")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", default=4, type=int)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (args.cpu_threads < 1 or (args.preflight and (args.run_id or args.resume))
            or (not args.preflight and not args.run_id)):
        parser.error("Preflight does not use a run ID or resume; training requires a run ID and positive thread count")
    run(args)
