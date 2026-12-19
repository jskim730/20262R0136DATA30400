"""Generate fixed-budget Contriever MaxSim + BM25 candidates for reranking."""

import argparse
import math
import os
from types import SimpleNamespace

import numpy as np
import torch

from .bm25 import BM25Config, BM25Index, deterministic_top_k
from .category_hierarchy import seed_runtime
from .contriever_maxsim_data import fingerprint
from .contriever_maxsim_training import log
from .contriever_stage2_mining import fusion_rank
from .contriever_stage2_training import initial_weights, model_contract
from .contriever_submission import load_contriever_data, load_stage1, rank_maxsim
from .dense_experiment import read_json, resolve, write_json
from .encoder_data import file_sha256
from .lora_training import run_directory
from .maxsim_experiment import atomic_npz
from .review_memory import verify_originals


def hybrid_candidates(dense, lexical, depth, constant, bm25_weight):
    """Return [queries, depth] catalog positions. Both sources are ranked and deduplicated."""
    if (dense.ndim != 2 or lexical.ndim != 2 or len(dense) != len(lexical)
            or not len(dense) or not 0 < depth <= dense.shape[1]):
        raise ValueError("Rank matrices must align and dense ranks must cover the candidate budget")
    return np.asarray([fusion_rank(d, b, constant, bm25_weight)[:depth]
                       for d, b in zip(dense, lexical)], dtype=np.int32)


def rank_bm25(catalog, queries, policy, depth, path, identity):
    shape = (len(queries), depth)
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            rows, values = saved["rows"], saved["scores"]
            done = int(saved["done"].item())
            if (saved["identity"].item() != identity or rows.shape != shape or values.shape != shape
                    or not 0 <= done <= len(queries) or not np.isfinite(values[:done]).all()
                    or rows.dtype != np.int32 or np.any((rows[:done] < 0) | (rows[:done] >= len(catalog)))
                    or np.any(np.diff(np.sort(rows[:done], axis=1), axis=1) == 0)):
                raise ValueError("BM25 progress differs from this run")
    else:
        rows = np.full(shape, -1, dtype=np.int32)
        values = np.zeros(shape, dtype=np.float64)
        done = 0
    if done == len(queries):
        return rows, values
    index = BM25Index(catalog, BM25Config(**policy))
    for i in range(done, len(queries)):
        reviews = [review["text"] for review in queries[i]["reviews"]]
        scores, _ = index.score(index.config.review_separator.join(reviews), reviews)
        rows[i] = deterministic_top_k(scores, depth)
        values[i] = scores[rows[i]]
        if (i + 1) % 500 == 0 or i + 1 == len(queries):
            atomic_npz(path, identity=identity, rows=rows, scores=values, done=i + 1)
            log("hybrid_bm25", done=i + 1, total=len(queries))
    return rows, values


def export_candidates(output, ranked, query_ids, catalog_ids):
    if (ranked.ndim != 2 or len(ranked) != len(query_ids)
            or np.any((ranked < 0) | (ranked >= len(catalog_ids)))
            or np.any(np.diff(np.sort(ranked, axis=1), axis=1) == 0)):
        raise ValueError("Candidates must be unique valid catalog rows for every query")
    atomic_npz(output / "candidates.npz", top_indices=ranked)
    write_json(output / "query_ids.json", query_ids)
    write_json(output / "catalog_ids.json", catalog_ids)
    return {name: file_sha256(output / name)
            for name in ("candidates.npz", "query_ids.json", "catalog_ids.json")}


def retrieve(config, args, stage1, data, weights, checkpoint, output, identity, device):
    if args.smoke:
        sizes = config["smoke"]
        data = SimpleNamespace(
            catalog=data.catalog[:sizes["catalog"]], catalog_ids=data.catalog_ids[:sizes["catalog"]],
            queries=data.queries[:sizes["queries"]], query_ids=data.query_ids[:sizes["queries"]],
            taxonomy=data.taxonomy,
        )
    fusion = config["fusion"]
    lexical, _ = rank_bm25(data.catalog, data.queries, config["bm25_policy"],
                           min(len(data.catalog), fusion["bm25_depth"]), output / "bm25_ranks.npz", identity)
    dense = rank_maxsim(args, data, device, stage1, weights, min(len(data.catalog), fusion["dense_depth"]),
                        output / "dense_ranks.npz", identity,
                        full_finetuning=checkpoint.get("encoder_mode") == "full")
    ranked = hybrid_candidates(dense, lexical, config["candidate_depth"], fusion["constant"],
                               fusion["bm25_weight"])
    hashes = export_candidates(output, ranked, data.query_ids, data.catalog_ids)
    return {"queries": len(ranked), "catalog": len(data.catalog), "candidates_per_query": ranked.shape[1],
            "artifact_sha256": hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("evaluate", "retrieve"))
    parser.add_argument("--config", default="configs/contriever_hybrid.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--catalog-device", choices=("cpu", "gpu"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--encode-batch", type=int)
    parser.add_argument("--cache-dir")
    parser.add_argument("--smoke", action="store_true", help="Retrieve for four queries and a small catalog")
    parser.add_argument("--checkpoint", help="Stage 2 weight .pt file or run archive containing best.pt")
    parser.add_argument("--with-lambdamart", action="store_true", help="Include the 5-fold CPU comparisons")
    args = parser.parse_args()
    if args.cpu_threads <= 0 or (args.encode_batch is not None and args.encode_batch <= 0):
        parser.error("CPU threads and encode batch must be positive")
    if args.mode == "evaluate" and (args.smoke or args.checkpoint):
        parser.error("Saved evaluation uses the checkpoint members declared in config")
    if args.mode == "retrieve" and args.with_lambdamart:
        parser.error("--with-lambdamart is available for evaluate")
    device = torch.device("cpu" if args.mode == "evaluate" else args.device)
    if (device.type not in {"cpu", "cuda"} or (device.type == "cpu" and args.catalog_device == "gpu")
            or (device.type == "cuda" and not torch.cuda.is_available())):
        parser.error("Choose an available CPU/CUDA device and compatible catalog placement")

    config = read_json(resolve(args.config))
    config["bm25_policy"] = BM25Config.load(resolve(config["bm25_config"])).to_dict()
    config["bm25_policy"]["product_fields"] = list(config["bm25_policy"]["product_fields"])
    fusion = config["fusion"]
    if (not 10 <= config["candidate_depth"] <= fusion["dense_depth"] or fusion["bm25_depth"] < 1
            or not math.isfinite(fusion["constant"]) or fusion["constant"] <= 0
            or not 0 < fusion["bm25_weight"] < 1):
        parser.error("Invalid candidate depth or RRF parameters")
    if args.mode == "evaluate" and config["candidate_depth"] < 100:
        parser.error("Evaluation requires at least 100 output candidates")
    originals = verify_originals()
    torch.set_num_threads(args.cpu_threads)
    submission = read_json(resolve(config["submission_config"]))
    stage1, expected, catalog_ids, checkpoints = load_stage1(submission)
    data = load_contriever_data(stage1, expected, catalog_ids)
    weights, checkpoint = checkpoints[5]
    if args.checkpoint:
        weights, checkpoint = initial_weights(resolve(args.checkpoint), model_contract(stage1, expected))
    stage1["cache_dir"] = str(resolve(args.cache_dir or stage1["cache_dir"]))
    if args.encode_batch is not None:
        stage1["evaluation"]["encode_batch"] = args.encode_batch
    seed_runtime(stage1["seed"], args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    execution = {"mode": args.mode, "config": config, "inputs": data.hashes, "originals_verified": originals,
                 "checkpoint": checkpoint, "stage1_archive_sha256": submission["stage1_archive_sha256"],
                 "smoke": args.smoke, "with_lambdamart": args.with_lambdamart, "device": str(device),
                 "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                 "catalog_device": args.catalog_device, "encode_batch": stage1["evaluation"]["encode_batch"],
                 "cpu_threads": args.cpu_threads, "torch": str(torch.__version__)}
    identity = fingerprint(execution)
    output = run_directory(args.run_id)
    if args.resume:
        if read_json(output / "execution.json") != execution:
            raise ValueError("Run inputs or runtime differ from the saved run")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "execution.json", execution)
    log("hybrid_inputs_verified", catalog=len(data.catalog), mode=args.mode, device=str(device))
    if args.mode == "evaluate":
        from .contriever_hybrid_evaluation import evaluate

        result = evaluate(config, submission, stage1, expected, data, output, identity, args)
    else:
        result = retrieve(config, args, stage1, data, weights, checkpoint, output, identity, device)
    write_json(output / "summary.json", {**execution, "status": "complete", **result})
    log("hybrid_complete", output=str(output), **result)
