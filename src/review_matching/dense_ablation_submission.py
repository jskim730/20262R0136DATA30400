"""Export a full-catalog Kaggle Top-10 CSV from either completed Stage 1 ablation."""

import argparse
import os

import numpy as np
import torch

from .category_hierarchy import seed_runtime
from .contriever_maxsim_data import fingerprint
from .contriever_maxsim_training import log, validate_config
from .contriever_submission import load_contriever_data, rank_maxsim
from .dense_experiment import read_json, resolve, write_json
from .dense_submission import write_submission
from .encoder_data import file_sha256
from .lora_training import run_directory
from .preprocessing import verify_originals


def load_run(folder, arm, checkpoint_sha):
    config = read_json(folder / "config.json")
    validate_config(config)
    scoring = "pooled" if arm == "pooled" else "maxsim"
    expected_weight = 0.1 if arm == "pooled" else 0
    if (config.get("scoring", "maxsim") != scoring or any(
            config["category"][key] != expected_weight for key in ("query_weight", "doc_weight"))):
        raise ValueError("Training run does not match the requested ablation arm")
    summary = read_json(folder / "summary.json")
    if (summary["smoke"] or summary["precision"] != "torch.float32"
            or summary["completed_epochs"] != [1, 2, 3, 4, 5] or summary["updates"] != 2815):
        raise ValueError("Expected the completed FP32 epoch 5 training run")
    checkpoint = folder / "epoch_05.pt"
    if file_sha256(checkpoint) != checkpoint_sha:
        raise ValueError("Epoch 5 checkpoint SHA-256 differs from the verified training result")
    receipt = read_json(folder / "execution.json")["frozen_from"]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = saved["model"]
    if (saved["epoch"] != 5 or saved["identity"] != receipt["new_identity"] or not weights
            or any(not torch.isfinite(tensor).all() for tensor in weights.values())):
        raise ValueError("Invalid epoch 5 checkpoint identity or parameters")
    with np.load(folder / "validation_05.npz", allow_pickle=False) as validated:
        if validated["identity"].item() != checkpoint_sha or int(validated["done"].item()) != 2000:
            raise ValueError("Checkpoint differs from the completed epoch 5 validation")
    data = load_contriever_data(config, read_json(folder / "inputs.json"), read_json(folder / "catalog_ids.json"))
    if (len(data.queries), len(data.catalog)) != (19_858, 50_000):
        raise ValueError("Expected the full test queries and catalog")
    return config, weights, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("nocat", "pooled"))
    parser.add_argument("--training-run", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--catalog-device", choices=("cpu", "gpu"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-data", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.check_data and not args.run_id:
        parser.error("--run-id is required for inference")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"} or (device.type == "cpu" and args.catalog_device == "gpu"):
        parser.error("Choose a CPU or CUDA device and a compatible catalog placement")
    if not args.check_data and device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    torch.set_num_threads(4)
    originals = verify_originals()
    source = resolve(args.training_run)
    config, weights, data = load_run(source, args.arm, args.checkpoint_sha256)
    log("submission_inputs_verified", arm=args.arm, checkpoint_sha256=args.checkpoint_sha256,
        training_run=source.name, catalog=len(data.catalog), test_queries=len(data.queries), originals=originals,
        **data.hashes)
    if args.check_data:
        return
    if args.smoke:
        data.queries, data.query_ids = data.queries[:4], data.query_ids[:4]
        data.catalog, data.catalog_ids = data.catalog[:128], data.catalog_ids[:128]
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    seed_runtime(config["seed"], config["training"]["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    if args.arm == "pooled":
        # The [B, 5, C] pooled similarity fits in a single full-catalog tile.
        config["evaluation"]["doc_tile"] = len(data.catalog)
    output = run_directory(args.run_id)
    execution = {"arm": args.arm, "training_run": source.name, "epoch": 5,
                 "checkpoint_sha256": args.checkpoint_sha256, "inputs": data.hashes,
                 "inference_config": config, "test_queries": len(data.queries), "catalog": len(data.catalog),
                 "device": str(device), "catalog_device": args.catalog_device, "torch": str(torch.__version__),
                 "smoke": args.smoke, "aggregation": "top3", "precision": "float32"}
    execution_path = output / "execution.json"
    if args.resume:
        if read_json(execution_path) != execution:
            raise ValueError("Inference options or inputs differ from the saved run")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(execution_path, execution)

    profile = {}
    ranked, scores = rank_maxsim(args, data, device, config, weights, 10, output / "ranks.npz",
                                 fingerprint(execution), with_scores=True, profile=profile)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite Top-10 scores")
    suffix = "preview" if args.smoke else "submission"
    filename = f"contriever_abl_{args.arm}_e5_{suffix}.csv"
    staged = output / f".{filename}.tmp"
    staged.unlink(missing_ok=True)
    verified = write_submission(staged, data.query_ids, data.catalog_ids, ranked)
    staged.replace(output / filename)
    summary = {**execution, "status": "complete", "csv": filename,
               "csv_sha256": file_sha256(output / filename), "validation": verified, "profile": profile}
    staged_json = output / ".summary.tmp.json"
    write_json(staged_json, summary)
    staged_json.replace(output / "summary.json")
    log("submission_complete", arm=args.arm, file=filename, queries=len(ranked), sha256=summary["csv_sha256"],
        smoke=args.smoke)
