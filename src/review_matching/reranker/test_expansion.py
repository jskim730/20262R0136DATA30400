"""Extend the test candidates from Top-200 to Top-500 and score ranks 201-500."""

import argparse
import os
from types import SimpleNamespace

import numpy as np
import torch
import transformers

from ..common.io import atomic_npz, file_sha256, fingerprint, read_json, resolve, save_json, verify_originals
from ..common.runs import lock_run, run_directory, run_folder, seed_runtime
from .candidates import Retrieval
from .expansion import config_at, score
from .expansion_evaluation import read_scores
from .expansion_scoring import stage2_test_cohort
from ..retrieval.stage2_rrf import load_policy, save_test_candidates


def load_candidates(cfg, retrieval, folder, depth):
    options = {**cfg, "probe": {**cfg["probe"], "depth": depth}, "stage2_test_run": str(folder)}
    return stage2_test_cohort(options, retrieval, False), options


def partition(base, expanded):
    width = base.rows.shape[1]
    if (expanded.rows.shape[1] <= width or not np.array_equal(base.indices, expanded.indices)
            or not np.array_equal(base.rows, expanded.rows[:, :width])):
        raise ValueError("Expanded candidates must preserve every base candidate in order")
    return expanded.rows[:, width:]


def prepare(cfg, retrieval, args, output):
    base, _ = load_candidates(cfg, retrieval, args.base_candidates, cfg["probe"]["depth"])
    run_folder(output, {"base_source": base.source, "stage2_rrf": cfg["stage2_rrf"],
                        "source_run": args.test_source_run, "depth": args.depth}, args.resume)
    save_test_candidates(output, retrieval, args.depth, cfg["stage2_rrf"], args.test_source_run)
    expanded, _ = load_candidates(cfg, retrieval, output, args.depth)
    rows = partition(base, expanded)
    tail_folder = output / "tail"
    tail_folder.mkdir(exist_ok=True)
    artifact = tail_folder / "test_candidates.npz"
    atomic_npz(artifact, rows=rows, query_ids=np.asarray(retrieval.data.query_ids),
               catalog_ids=np.asarray(retrieval.data.catalog_ids))
    attachable = int(np.isin(rows, retrieval.gold).sum())
    pairs = rows.size + 2 * attachable
    save_json(tail_folder / "summary.json", {
        **read_json(output / "summary.json"), "depth": rows.shape[1],
        "attachable": attachable, "pairs": pairs, "source": expanded.source,
        "artifact_sha256": {artifact.name: file_sha256(artifact)},
    })
    tail, _ = load_candidates(cfg, retrieval, tail_folder, rows.shape[1])
    save_json(output / "expansion.json", {"base_source": base.source, "expanded_source": expanded.source,
              "tail_source": tail.source, "base_depth": base.rows.shape[1], "depth": args.depth,
              "queries": len(rows), "tail_pairs": pairs})


def load_expansion(cfg, retrieval, args):
    folder = resolve(args.expansion)
    manifest = read_json(folder / "expansion.json")
    base, base_cfg = load_candidates(cfg, retrieval, args.base_candidates, manifest["base_depth"])
    expanded, _ = load_candidates(cfg, retrieval, folder, manifest["depth"])
    tail_rows = partition(base, expanded)
    tail, tail_cfg = load_candidates(cfg, retrieval, folder / "tail", tail_rows.shape[1])
    if (not np.array_equal(tail_rows, tail.rows) or not np.array_equal(expanded.indices, tail.indices)
            or (base.source, expanded.source, tail.source) != tuple(
                manifest[key] for key in ("base_source", "expanded_source", "tail_source"))):
        raise ValueError("Expanded candidates do not match the verified base and tail")
    return base, expanded, tail, base_cfg, tail_cfg


def read_part(path, cfg, data, retrieval):
    values, receipt, summary = read_scores(path, cfg, data, "test", "all", retrieval)
    if (summary["identity"] != fingerprint(receipt) or receipt["smoke"] or receipt["full_review"]
            or receipt["controls"]):
        raise ValueError("Expected the original complete, bundle-averaged test scores")
    return values["scores"], receipt, summary["artifact_sha256"]["scores.npz"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--base-candidates", required=True)
    parser.add_argument("--config", default="configs/modernbert_document_expansion.json")
    parser.add_argument("--stage2-rrf-config", default="configs/contriever_stage2_rrf.json")
    parser.add_argument("--depth", type=int)
    parser.add_argument("--test-source-run")
    parser.add_argument("--expansion")
    parser.add_argument("--train-run")
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--score-gpus", type=int, nargs="+")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    required = {"prepare": ("depth", "test_source_run"), "score": ("expansion", "train_run", "epoch")}
    for key in required[args.mode]:
        if getattr(args, key) is None:
            parser.error(f"{args.mode} requires --{key.replace('_', '-')}")
    if min(args.cpu_threads, args.batch_size, args.epoch or 1) < 1:
        parser.error("Threads, batch size and epoch must be positive")
    devices = args.score_gpus or []
    if devices and (args.mode != "score" or len(devices) != len(set(devices)) or min(devices) < 0
                    or max(devices) >= torch.cuda.device_count()):
        parser.error("--score-gpus requires distinct visible CUDA devices in score mode")

    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    cfg = config_at(args.config)
    cfg["stage2_rrf"] = load_policy(args.stage2_rrf_config)
    seed_runtime(cfg["base"]["seed"], args.cpu_threads)
    verify_originals()
    retrieval = Retrieval(cfg["base"])
    output = run_directory(args.run_id)
    with lock_run(output):
        if args.mode == "prepare":
            if not cfg["probe"]["depth"] < args.depth <= retrieval.fusion["dense_depth"]:
                parser.error("Depth must exceed the base depth and fit the cached dense rankings")
            prepare(cfg, retrieval, args, output)
        else:
            _, _, _, _, tail_cfg = load_expansion(cfg, retrieval, args)
            runtime = {"torch": str(torch.__version__), "transformers": transformers.__version__,
                       "device": "cpu", "device_name": "CPU", "cuda": torch.version.cuda,
                       "threads": args.cpu_threads, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                       "score_device_names": [torch.cuda.get_device_name(i) for i in devices]}
            score(tail_cfg, SimpleNamespace(**vars(args), kind="test", half="all", smoke=False,
                                            precision="float32", device="cpu", offline=True),
                  retrieval, output, runtime)
    print(output)
