"""D_new: candidate snapshots, training with dated sibling-review attachments, and scoring."""

import argparse
from copy import deepcopy
import os
from pathlib import Path

import numpy as np
import torch
import transformers

from ..common.io import check_hashes, file_sha256, fingerprint, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory, run_folder, seed_runtime
from .candidates import Retrieval
from .expansion_evaluation import read_scores
from .expansion_inputs import audit_review_boundary, ExpansionPairs, PairEncoder
from .expansion_scoring import cohort, score_all, subset, train_cohort, write_train_negatives
from .modernbert import model_settings, tokenizer_files
from .training import amp, calibrate_microbatch, last_epoch, load_model, train_model
from ..retrieval.stage2_rrf import (load_policy, save_five_review_candidates, save_stage1_dev_candidates,
                                    save_test_candidates)


ARM = "D_new"
# Training arms: (dated attachments on, loss). C_new is D_new's no-attachment control and C_new_bce
# changes only its loss; both keep D_new's initialization, data, groups, seed and LR schedule.
ARMS = {"D_new": (True, "listwise_ce"), "C_new": (False, "listwise_ce"), "C_new_bce": (False, "bce")}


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
    config["code_sha256"] = {p.name: file_sha256(p) for p in sorted(code.glob("expansion*.py"))}
    config["code_sha256"]["training.py"] = file_sha256(code / "training.py")
    return config


def train(cfg, args, retrieval, output, runtime):
    """Train D_new (dated training-review attachments) or a no-attachment control arm."""
    base = cfg["base"]
    expand, loss = ARMS[args.arm]
    settings = deepcopy(base["training"])
    settings.update(cfg["main"])
    # Keys are added only when they differ from D_new's, so archived D_new receipts stay identical.
    if loss != "listwise_ce":
        settings["loss"] = loss
    if args.stop_after_epoch:
        settings["stop_after_epoch"] = args.stop_after_epoch
        last_epoch(settings)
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
    train_rows, negatives, mining_sha = retrieval.load_mining(base, resolve(args.mining_run or cfg["mining_run"]),
                                                              args.smoke)
    audit = audit_review_boundary(retrieval)
    original, cache = model_settings(base)
    spec = {**original, "max_length": cfg["smoke_length"] if args.smoke else cfg["max_length"]}
    device = torch.device(args.device)
    model, tokenizer = load_model(spec, cache, device, args.offline, settings["gradient_checkpointing"])
    probabilities = cfg["query_review_probabilities"]
    encoder = PairEncoder(tokenizer, retrieval.data.train, retrieval.data.catalog, retrieval.stage1["product_fields"],
                          retrieval.data.train, spec["max_length"], cfg["reference_token_limit"], expand)
    pairs = ExpansionPairs(retrieval, train_rows, negatives, encoder, probabilities, expand)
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
               "queries": train_rows.tolist(), "retrieval": retrieval.identity,
               "initialization": {"model_revision": spec["revision"]},
               "dates": expand, "attach": expand, "review_limit": cfg["reference_token_limit"],
               "probabilities": probabilities, "tokenizer_sha256": tokenizer_files(tokenizer), "audit": audit,
               "config_sha256": cfg["sha256"], "code_sha256": cfg["code_sha256"], "auto_microbatch": options}
    run_folder(output, receipt, args.resume)
    if calibration is not None:
        save_json(output/"microbatch_calibration.json", calibration)
    if not (output/"summary.json").is_file():
        train_model(model, pairs, settings, base["seed"], device, output, fingerprint(receipt), args.resume)
    else:
        result = read_json(output/"summary.json")
        if result["identity"] != fingerprint(receipt) or len(result["epochs"]) != last_epoch(settings):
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
    """Score fixed candidates with a D_new, R2 or R2_FULL checkpoint."""
    base = cfg["base"]
    folder = resolve(args.train_run)
    parent = read_json(folder/"execution.json")
    summary = read_json(folder/"summary.json")
    if (fingerprint(parent) != summary["identity"] or parent["retrieval"] != retrieval.identity
            or parent["smoke"] != args.smoke or parent["mode"] != "train"
            or parent["config_sha256"] != cfg["sha256"]):
        raise ValueError("Use a completed checkpoint with matching retrieval inputs and configuration")
    checkpoint = next(entry for entry in summary["epochs"] if entry["epoch"] == args.epoch)
    check_hashes(folder, {checkpoint["file"]: checkpoint["sha256"]})
    original, cache = model_settings(base)
    tokenizer_sha = parent["tokenizer_sha256"]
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
    # full_review and controls stay in the receipt so new runs share the archived receipt schema.
    receipt = {"mode": "score", "kind": args.kind, "half": args.half, "arm": parent["arm"], "epoch": args.epoch,
               "smoke": args.smoke, "retrieval": retrieval.identity, "source": data.source,
               "settings": settings, "runtime": runtime, "devices": devices, "checkpoint_sha256": checkpoint["sha256"],
               "full_review": False, "controls": False, "tokenizer_sha256": tokenizer_sha,
               "config_sha256": cfg["sha256"], "code_sha256": cfg["code_sha256"]}
    if is_train:
        receipt.update(mining_sha256=mining_sha, attach=False)
    run_folder(output, receipt, args.resume)
    if (output/"summary.json").is_file():
        read_scores(output, cfg, data, args.kind, args.half, retrieval)
        return
    job = {**receipt, "identity": fingerprint(receipt), "weight_sha": checkpoint["sha256"],
           "tokenizer_sha": tokenizer_sha, "train_path": folder, "train_summary": summary, "offline": args.offline,
           "attach": not is_train and parent["attach"], "review_limit": parent["review_limit"],
           "dates": parent["dates"], "spec": parent["model"], "cache": cache,
           "probe_seed": cfg["probe"]["seed"], "seed": base["seed"], "threads": max(1, args.cpu_threads//len(devices)),
           "transition_margin": cfg["transition_margin"]}
    report = score_all(job, data, retrieval, output, devices)
    hashes = {"scores.npz": file_sha256(output/"scores.npz")}
    if is_train:
        negative_path = output/"hard_negatives.npz"
        report.update(write_train_negatives(output/"scores.npz", negative_path))
        hashes[negative_path.name] = file_sha256(negative_path)
    save_json(output/"summary.json", {**report, "identity": fingerprint(receipt), "artifact_sha256": hashes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare-stage1-dev", "train", "score", "prepare-stage2-five",
                                           "prepare-stage2-test"))
    parser.add_argument("--config", default="configs/modernbert_document_expansion.json")
    parser.add_argument("--stage2-rrf-config", default="configs/contriever_stage2_rrf.json")
    parser.add_argument("--stage2-probe-run", help="Stage 2 RRF dev probe run (score-overlap-probes)")
    parser.add_argument("--stage2-five-run", help="Five-review dev snapshot from prepare-stage2-five")
    parser.add_argument("--stage2-test-run", help="Test candidate snapshot from prepare-stage2-test")
    parser.add_argument("--test-query-subset",
                        help="npz with sorted query_rows: score only these test queries (canary scoring)")
    parser.add_argument("--test-source-run", help="Completed Contriever hybrid test run with all search caches")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--train-run")
    parser.add_argument("--mining-run")
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--arm", choices=tuple(ARMS), default=ARM,
                        help="Training arm: D_new, its no-attachment control C_new, or C_new with pointwise BCE")
    parser.add_argument("--stop-after-epoch", type=int,
                        help="Stop training after this epoch; the LR schedule still spans the configured epochs")
    parser.add_argument("--kind", choices=("probe", "five", "test", "train"), default="probe")
    parser.add_argument("--half", choices=("fit", "assessment", "all"), default="all")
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
    required = {"score": ["train_run", "epoch"], "prepare-stage2-test": ["test_source_run"]}
    for key in required.get(args.mode, []):
        if not getattr(args, key):
            parser.error(f"{args.mode} requires --{key.replace('_', '-')}")
    if bool(args.stage2_probe_run) != bool(args.stage2_five_run):
        parser.error("Provide both --stage2-probe-run and --stage2-five-run")
    if args.stage2_probe_run and (args.mode != "score" or args.kind in ("test", "train")):
        parser.error("Stage 2 dev candidates apply to dev scoring")
    if args.stage2_test_run and not (args.mode == "score" and args.kind == "test"):
        parser.error("Stage 2 test candidates are for test scoring")
    if args.test_source_run and args.mode != "prepare-stage2-test":
        parser.error("--test-source-run is for prepare-stage2-test")
    if any(value is not None and value < 1 for value in (args.epoch, args.stop_after_epoch, args.batch_size,
                                                         args.cpu_threads,
                                                         args.microbatch_queries, args.calibration_updates)):
        parser.error("Epochs, batch sizes and threads must be positive")
    if (args.arm != ARM or args.stop_after_epoch) and args.mode != "train":
        parser.error("--arm and --stop-after-epoch are training options")
    if args.half != "all" and args.kind != "probe":
        parser.error("Only probes have fit and assessment halves")
    if args.kind == "train" and (args.mode != "score" or args.precision not in (None, "float32")):
        parser.error("Training pairs require score --kind train in float32")
    if args.resume and args.mode not in ("train", "score", "prepare-stage2-test"):
        parser.error("Resume is for training, scoring and Stage 2 test preparation")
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
    if args.kind == "train" and (args.precision or cfg["scoring"]["precision"]) != "float32":
        parser.error("Training pair scores must use float32")
    if args.stage2_probe_run or args.stage2_test_run or args.mode in ("prepare-stage2-five", "prepare-stage2-test"):
        cfg["stage2_rrf"] = load_policy(args.stage2_rrf_config)
    if args.stage2_probe_run:
        cfg["stage2_probe_run"], cfg["stage2_five_run"] = args.stage2_probe_run, args.stage2_five_run
    if args.stage2_test_run:
        cfg["stage2_test_run"] = args.stage2_test_run
    if args.test_query_subset:
        if not (args.mode == "score" and args.kind == "test" and args.stage2_test_run):
            parser.error("--test-query-subset is for score --kind test with --stage2-test-run")
        cfg["test_query_subset"] = args.test_query_subset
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
            if args.mode == "prepare-stage1-dev":
                save_stage1_dev_candidates(output, retrieval, cfg["probe"]["depth"])
            elif args.mode == "prepare-stage2-five":
                save_five_review_candidates(output, retrieval, cfg["probe"]["depth"], cfg["stage2_rrf"])
            else:
                save_test_candidates(output, retrieval, cfg["probe"]["depth"], cfg["stage2_rrf"], args.test_source_run)
    print(output)
