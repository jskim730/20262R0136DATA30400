"""Reproduce the selected R2_FULL submission from archived or fresh scores."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from .category_hierarchy import seed_runtime
from .contriever_stage2_rrf import load_policy
from .dense_experiment import read_json, resolve
from .document_expansion import config_at, verify_originals
from .document_expansion_evaluation import fusion_inputs
from .encoder_data import file_sha256
from .full_data_export import full_checkpoint
from .fusion_calibration_exploration import METHOD, frozen_logistic, fused, rank_fusion_strengths, test_evidence
from .lora_training import run_directory
from .modernbert_candidates import Retrieval, lock_run, save_json
from .review_memory import write_submission
from .stage2_test_expansion import load_expansion, read_part


def run_stage(script, arguments):
    subprocess.run([sys.executable, str(resolve(f"scripts/{script}")), *map(str, arguments)], check=True)


def rescore(args, options, expansion, head_run, tail_run, epoch):
    common = [
        "--config", options["document_expansion_config"],
        "--stage2-rrf-config", options["stage2_rrf_config"],
        "--train-run", options["train_run"], "--epoch", epoch,
        "--cpu-threads", args.cpu_threads,
    ]
    if args.score_gpus:
        common.extend(["--score-gpus", *args.score_gpus])
    for script, command, run in (
        ("modernbert_document_expansion.py",
         ["score", "--kind", "test", "--stage2-test-run", options["base_candidates"], "--offline"], head_run),
        ("stage2_test_expansion.py",
         ["score", "--base-candidates", options["base_candidates"], "--expansion", expansion], tail_run),
    ):
        if run.is_dir():
            command.append("--resume")
        run_stage(script, [*command, "--run-id", run.name, *common])


def export(output, args, options):
    result_record = read_json(resolve(options["result_record"]))
    result = result_record["submissions"][options["result_id"]]
    cfg = config_at(options["document_expansion_config"])
    cfg["stage2_rrf"] = load_policy(options["stage2_rrf_config"])
    seed_runtime(cfg["base"]["seed"], args.cpu_threads)
    verify_originals()
    retrieval = Retrieval(cfg["base"])

    calibration = resolve(options["calibration_run"])
    calibration_sha = file_sha256(calibration / "r2full_dev.json")
    if calibration_sha != options["calibration_sha256"] or result_record["calibration"]["fusion_method"] != METHOD:
        raise ValueError("Fusion calibration differs from the final R2_FULL run")
    fit, ce_temperature, fusion_temperature = frozen_logistic(calibration)
    if fusion_temperature != result["column_norm_temperature"]:
        raise ValueError("Column normalization temperature differs from the selected submission")
    train_options = read_json(resolve(options["training_config"]))["full_data"]
    checkpoint = full_checkpoint(options["train_run"], train_options)
    if checkpoint != result_record["checkpoint_sha256"]:
        raise ValueError("Use the checkpoint corresponding to the selected submission")

    expansion = options["expansion"]
    if args.test_source_run:
        candidate_run = run_directory(f"{args.run_id}_candidates")
        if not (candidate_run / "expansion.json").is_file():
            prepare = [
                "prepare", "--run-id", candidate_run.name, "--depth", result["candidate_depth"],
                "--config", options["document_expansion_config"],
                "--stage2-rrf-config", options["stage2_rrf_config"],
                "--base-candidates", options["base_candidates"], "--test-source-run", args.test_source_run,
                "--cpu-threads", args.cpu_threads,
            ]
            if candidate_run.is_dir():
                prepare.append("--resume")
            run_stage("stage2_test_expansion.py", prepare)
        expansion = candidate_run
    base, wide, tail, base_cfg, tail_cfg = load_expansion(
        cfg, retrieval, SimpleNamespace(base_candidates=options["base_candidates"], expansion=expansion))
    expected = result_record["score_inputs"]
    if (wide.rows.shape != (result_record["queries"], result["candidate_depth"])
            or (base.source, wide.source, tail.source) != (
                expected["top200"]["candidate_source"], expected["top500_candidate_source"],
                expected["201_500"]["candidate_source"])):
        raise ValueError("Candidate order, depth or query count differs from the selected submission")

    head_run, tail_run = resolve(options["base_scores"]), resolve(options["tail_scores"])
    if args.mode == "rescore":
        head_run = run_directory(f"{args.run_id}_top200")
        tail_run = run_directory(f"{args.run_id}_tail")
        rescore(args, options, expansion, head_run, tail_run, result_record["epoch"])
    head, first, head_sha = read_part(head_run, base_cfg, base, retrieval)
    extra, second, tail_sha = read_part(tail_run, tail_cfg, tail, retrieval)
    shared = ("arm", "epoch", "checkpoint_sha256", "tokenizer_sha256", "settings", "code_sha256")
    if ((first["arm"], first["epoch"], first["checkpoint_sha256"], first["settings"]) !=
            (result_record["arm"], result_record["epoch"], checkpoint, cfg["scoring"])
            or any(first[key] != second[key] for key in shared)):
        raise ValueError("Head and tail must use the selected checkpoint and matching FP32 settings")
    if args.mode == "replay" and (head_sha, tail_sha) != (expected["top200"]["sha256"], expected["201_500"]["sha256"]):
        raise ValueError("Replay requires the archived scores used in the selected submission")

    query_ids, evidence = test_evidence(cfg, retrieval, wide)
    rows, features = fusion_inputs(wide.rows, np.concatenate((head, extra), axis=1), evidence, ce_temperature, METHOD)
    scores = fused(features, fit)
    del features
    catalog_ids = retrieval.data.catalog_ids
    strength = result["column_norm_strength"]
    ranked, = rank_fusion_strengths(rows, scores, len(catalog_ids), fusion_temperature, [strength]).values()

    with TemporaryDirectory(dir=output.parent) as scratch:
        staged = Path(scratch) / output.name
        staged.mkdir()
        csv_path = staged / "submission.csv"
        write_submission(csv_path, query_ids, catalog_ids, ranked)
        digest = file_sha256(csv_path)
        expected_digest = result["submission_sha256"]
        matches = digest == expected_digest
        if args.mode == "replay" and not matches:
            raise ValueError(f"Replay CSV checksum mismatch: expected {expected_digest}, got {digest}")
        save_json(staged / "summary.json", {
            "mode": args.mode, "result_id": options["result_id"], "queries": len(query_ids),
            "candidate_depth": result["candidate_depth"], "candidate_source": wide.source,
            "checkpoint_sha256": checkpoint, "calibration_sha256": calibration_sha,
            "score_sha256": {"top200": head_sha, "201_500": tail_sha},
            "fusion_method": METHOD, "column_norm_temperature": fusion_temperature, "column_norm_strength": strength,
            "submission_sha256": digest, "expected_submission_sha256": expected_digest, "matches_reference": matches,
        })
        staged.rename(output)
    print(f"{output / 'submission.csv'}\nSHA-256: {digest}\nMatches reference: {matches}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "rescore"))
    parser.add_argument("--run-id", required=True, help="Unique name for the output under runs/")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--score-gpus", type=int, nargs="+", help="Visible CUDA indices for rescore, default CPU")
    parser.add_argument("--test-source-run", help="Rebuild Top-500 from a completed hybrid test rank cache before rescoring")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.mode == "replay" and (args.score_gpus or args.test_source_run):
        parser.error("--score-gpus and --test-source-run require rescore")
    if args.score_gpus and (len(set(args.score_gpus)) != len(args.score_gpus)
                            or min(args.score_gpus) < 0 or max(args.score_gpus) >= torch.cuda.device_count()):
        parser.error("--score-gpus requires distinct visible CUDA indices")
    output = run_directory(args.run_id)
    try:
        with lock_run(output):
            if output.exists():
                raise ValueError(f"Final output already exists: {output}. Use a new --run-id.")
            export(output, args, read_json(resolve("configs/final_submission.json")))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Final submission failed: {error}\n")
