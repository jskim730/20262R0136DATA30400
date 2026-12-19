"""Reproduce the selected R2_FULL submission from archived or fresh scores.

Modes:
  replay     archived test scores -> the exact submitted CSV (SHA-256 must match)
  rescore    the archived R2_FULL checkpoint scores the test candidates again on this machine
  retrained  scores from a full retraining (`run_all.sh full`); the checkpoint, calibration and
             candidates are new, so only their internal consistency is checked, not identity with
             the submitted run
"""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import shutil

import numpy as np
import torch

from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory, seed_runtime
from ..common.submission import write_submission
from .calibration import frozen_logistic, full_checkpoint, fused, METHOD, rank_fusion_strengths, test_evidence
from ..reranker.candidates import Retrieval
from ..reranker.expansion import config_at
from ..reranker.expansion_evaluation import fusion_inputs
from ..reranker.test_expansion import load_expansion, read_part
from ..retrieval.stage2_rrf import load_policy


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
        ("09_dnew.py",
         ["score", "--kind", "test", "--stage2-test-run", options["base_candidates"], "--offline"], head_run),
        ("12_test_top500.py",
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

    archived = resolve(options["calibration_run"])
    if (file_sha256(archived / "r2full_dev.json") != options["calibration_sha256"]
            or result_record["calibration"]["fusion_method"] != METHOD):
        raise ValueError("Archived fusion calibration differs from the final R2_FULL run")
    calibration = resolve(args.calibration_run) if args.calibration_run else archived
    calibration_sha = file_sha256(calibration / "r2full_dev.json")
    fit, ce_temperature, fusion_temperature = frozen_logistic(calibration)
    if calibration != archived:
        # A recomputed calibration differs from the archive only by float summation order (~1e-14).
        reference = frozen_logistic(archived)
        same = all(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-9, atol=1e-12)
                   for a, b in zip((*fit, ce_temperature, fusion_temperature), (*reference[0], *reference[1:])))
        if not same:
            raise ValueError("Recomputed fusion calibration differs from the archived R2_FULL calibration")
    retrained = args.mode == "retrained"
    if not retrained and not np.isclose(fusion_temperature, result["column_norm_temperature"], rtol=1e-9, atol=0):
        raise ValueError("Column normalization temperature differs from the selected submission")
    train_options = read_json(resolve(options["training_config"]))["full_data"]
    checkpoint = full_checkpoint(options["train_run"], train_options)
    if not retrained and checkpoint != result_record["checkpoint_sha256"]:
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
            run_stage("12_test_top500.py", prepare)
        expansion = candidate_run
    base, wide, tail, base_cfg, tail_cfg = load_expansion(
        cfg, retrieval, SimpleNamespace(base_candidates=options["base_candidates"], expansion=expansion))
    expected = result_record["score_inputs"]
    if (wide.rows.shape != (result_record["queries"], result["candidate_depth"])
            or not retrained and (base.source, wide.source, tail.source) != (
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
        if args.student_id:
            shutil.copyfile(csv_path, staged / f"{args.student_id}_final.csv")
        staged.rename(output)
    print(f"{output / 'submission.csv'}\nSHA-256: {digest}\nMatches reference: {matches}")
    if args.student_id:
        print(f"Kaggle file: {output / (args.student_id + '_final.csv')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "rescore", "retrained"))
    parser.add_argument("--run-id", required=True, help="Unique name for the output under runs/")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--score-gpus", type=int, nargs="+", help="Visible CUDA indices for rescore, default CPU")
    parser.add_argument("--calibration-run", help="Recomputed fusion calibration run, default the archived one")
    parser.add_argument("--test-source-run", help="Rebuild Top-500 from a completed hybrid test rank cache before rescoring")
    parser.add_argument("--student-id", help="Also write <student-id>_final.csv, the Kaggle file name")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.mode != "rescore" and (args.score_gpus or args.test_source_run):
        parser.error("--score-gpus and --test-source-run require rescore")
    if args.student_id is not None and not args.student_id.isalnum():
        parser.error("--student-id must be letters and digits only")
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
