"""ModernBERT reranker base: negative mining, epoch-2 training (B0) and dev probe scoring."""

import argparse
from copy import deepcopy
from multiprocessing import get_context
from multiprocessing.connection import wait
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import transformers

from ..common.io import (atomic_npz, check_hashes, file_sha256, fingerprint, read_json, resolve, save_json,
                         verify_originals)
from ..common.runs import lock_run, log, run_directory, run_folder, seed_runtime
from ..data.loading import product_text, query_texts
from .candidates import Retrieval
from .overlap_split import review_orders, take_reviews
from .training import (amp, calibrate_microbatch, load_model, PairScorer, score_cache_identity, train_model,
                       TrainingPairs)
from ..retrieval.archives import rank_maxsim
from ..retrieval.hybrid import rank_bm25
from ..retrieval.metrics import gold_ranks, rank_metrics
from ..retrieval.stage2_rrf import load_policy, stage2_candidates, stage2_weights


def settings_for(config, args):
    settings = deepcopy(config)
    training = settings["training"]
    if args.precision:
        for section in (training, settings["scoring"]):
            section["precision"] = args.precision
    if args.microbatch_queries:
        training["microbatch_queries"] = args.microbatch_queries
    if args.batch_size:
        settings["scoring"]["batch_size"] = args.batch_size
    buckets = training["negative_buckets"]
    ends = [0, *(bucket[1] for bucket in buckets)]
    if (training["group_size"] < 2 or sum(bucket[2] for bucket in buckets) + 1 != training["group_size"]
            or any(not (left < first <= last and 0 < count <= last - first + 1)
                   for left, (first, last, count) in zip(ends, buckets))
            or not (ends[-1] < training["deep_fallback"][0] <= training["deep_fallback"][1] <= 500)
            or min(training["microbatch_queries"], training["effective_batch_queries"]) < 1
            or training["effective_batch_queries"] % training["microbatch_queries"]
            or any(training[key] < 1 for key in ("epochs", "checkpoint_every", "log_every"))
            or not (0 < training["learning_rate"] < np.inf and 0 <= training["warmup_fraction"] < 1)):
        raise ValueError("Invalid training group, batch or optimizer settings")
    if args.auto_microbatch:
        options = settings.get("auto_microbatch")
        if (not options or not options["candidates"] or min(options["candidates"]) < 1
                or len(set(options["candidates"])) != len(options["candidates"])
                or options["warmup_updates"] < 1 or options["timed_updates"] < 1
                or not 0 < options["max_memory_fraction"] <= 1):
            raise ValueError("Invalid automatic microbatch settings")
    return settings


def model_settings(config):
    zero = read_json(resolve(config["zero_shot_config"]))
    return zero["models"]["modernbert"], zero["cache_dir"]


def tokenizer_files(tokenizer):
    snapshot = Path(tokenizer.name_or_path)
    return {name: file_sha256(snapshot / name) for name in
            ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json") if (snapshot / name).is_file()}


def prepare_train(config, args, retrieval, spec, cache, device):
    train, negatives, mining_hash = retrieval.load_mining(config, resolve(args.mining_run), args.smoke)
    model, tokenizer = load_model(spec, cache, device, args.offline, config["training"]["gradient_checkpointing"])
    pairs = TrainingPairs(retrieval, train, negatives, tokenizer, spec["max_length"])
    return model, tokenizer, pairs, mining_hash


def train(config, args, retrieval, spec, cache, device, output, runtime):
    settings = config["training"].copy()
    amp(device, settings["precision"])
    if not args.resume and output.exists():
        raise FileExistsError(f"Run already exists: {output.name}. Use --resume or a new run ID")
    options = config["auto_microbatch"] if args.auto_microbatch else None
    if options is not None and args.resume:
        previous = read_json(output / "execution.json")
        if previous.get("auto_microbatch") != options:
            raise ValueError("Automatic microbatch settings differ from the interrupted run")
        settings["microbatch_queries"] = previous["training"]["microbatch_queries"]
    model, _, pairs, mining_hash = prepare_train(config, args, retrieval, spec, cache, device)
    calibration = None
    if options is not None and not args.resume:
        calibration = calibrate_microbatch(model, pairs, settings, options, config["seed"], device)
        settings["microbatch_queries"] = calibration["microbatch_queries"]
    receipt = {"model": spec, "training": settings, "seed": config["seed"], "retrieval": retrieval.identity,
               "smoke": args.smoke, "mining_sha256": mining_hash, "runtime": runtime}
    if options is not None:
        receipt["auto_microbatch"] = options
    run_folder(output, receipt, args.resume)
    if calibration is not None:
        save_json(output / "microbatch_calibration.json", calibration)
        log("modernbert_microbatch_selected", microbatch_queries=settings["microbatch_queries"])
    if (output / "summary.json").is_file():
        summary = read_json(output / "summary.json")
        if summary["identity"] != fingerprint(receipt) or len(summary["epochs"]) != settings["epochs"]:
            raise ValueError("Training summary differs from the requested schedule")
        check_hashes(output, {row["file"]: row["sha256"] for row in summary["epochs"]})
        return
    train_model(model, pairs, settings, config["seed"], device, output, fingerprint(receipt), args.resume)


def scorer_for(model, tokenizer, rows, retrieval, spec, device, scoring):
    queries = query_texts(rows, "concat")
    products = [product_text(row, retrieval.stage1["product_fields"]) for row in retrieval.data.catalog]
    return PairScorer(model, tokenizer, queries, products, device, spec["max_length"], scoring)


def training_run(config, args, retrieval, spec, *, epoch=None, run=None):
    folder = resolve(run or args.train_run)
    receipt = read_json(folder / "execution.json")
    summary = read_json(folder / "summary.json")
    if (receipt["model"] != spec or receipt["retrieval"] != retrieval.identity or receipt["smoke"] != args.smoke
            or summary["identity"] != fingerprint(receipt)
            or [row["epoch"] for row in summary["epochs"]] != list(range(1, receipt["training"]["epochs"] + 1))):
        raise ValueError("Use a completed ModernBERT train run with matching inputs")
    checkpoints = [row for row in summary["epochs"] if epoch is None or row["epoch"] == epoch]
    if not checkpoints:
        raise ValueError("Requested epoch is absent from the completed training run")
    check_hashes(folder, {row["file"]: row["sha256"] for row in checkpoints})
    return folder, summary


def load_epoch(model, folder, train_summary, epoch):
    checkpoint = train_summary["epochs"][epoch - 1]
    saved = torch.load(folder / checkpoint["file"], map_location="cpu", weights_only=True)
    if saved["identity"] != train_summary["identity"] or saved["epoch"] != epoch:
        raise ValueError("Epoch weights differ from the training receipt")
    model.load_state_dict(saved["model"])
    return checkpoint["sha256"]


def score_epoch_shard(job, queries, products, rows, path, span, device_name):
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    amp(device, job["scoring"]["precision"])
    seed_runtime(job["seed"], job["threads"])
    model, tokenizer = load_model(job["spec"], job["cache"], device, job["offline"])
    sha = load_epoch(model, job["folder"], job["train_summary"], job["epoch"])
    token_hashes = tokenizer_files(tokenizer)
    scorer = PairScorer(model, tokenizer, queries, products, device, job["spec"]["max_length"], job["scoring"])
    log("modernbert_shard_started", device=device_name, start=span[0], end=span[1], file=path.name)
    scorer.matrix(rows, path, [job["identity"], sha, token_hashes, span])
    save_json(path.with_suffix(".json"), {"checkpoint_sha256": sha, "tokenizer_sha256": token_hashes})


def epoch_score_parts(rows, path, count):
    if not 0 < count <= len(rows):
        raise ValueError("Need at least one query per scoring device")
    parts = []
    first = 0
    for shard, block in enumerate(np.array_split(rows, count)):
        stop = first + len(block)
        shard_path = path.with_name(f"{path.stem}_shard_{shard:02d}.npz")
        parts.append((block, [first, stop], shard_path))
        first = stop
    return parts


def read_complete_epoch_shard(candidates, shard_path, expected_identity=None):
    if not shard_path.is_file():
        raise ValueError(f"Scoring shard is missing: {shard_path.name}")
    with np.load(shard_path, allow_pickle=False) as saved:
        block = saved["scores"]
        seconds = float(saved["seconds"])
        if (int(saved["completed"]) != len(candidates) or block.shape != candidates.shape
                or block.dtype != np.float32 or not np.isfinite(block).all()
                or not np.isfinite(seconds) or seconds < 0
                or (expected_identity is not None and saved["identity"].item() != expected_identity)):
            raise ValueError(f"Invalid or incomplete scoring shard: {shard_path.name}")
    return block, seconds


def merge_epoch_logits(job, parts, path, token_hashes):
    blocks, times = [], []
    sha = job["train_summary"]["epochs"][job["epoch"] - 1]["sha256"]
    for candidates, span, shard_path in parts:
        offsets = np.arange(len(candidates) + 1) * candidates.shape[1]
        expected = score_cache_identity(candidates.ravel(), offsets, candidates.shape, job["scoring"],
                                        [job["identity"], sha, token_hashes, span])
        scores, seconds = read_complete_epoch_shard(candidates, shard_path, expected)
        blocks.append(scores)
        times.append(seconds)
    logits = np.concatenate(blocks, axis=0)
    atomic_npz(path, scores=logits, completed=len(logits), seconds=max(times), identity=job["identity"])
    return logits, sha, token_hashes


def parallel_epoch_logits(job, queries, rows, products, path, devices):
    """Score contiguous query slices on separate devices and merge in query order."""
    ctx = get_context("spawn")
    parts = epoch_score_parts(rows, path, len(devices))
    workers = []
    for shard, ((block, span, shard_path), device) in enumerate(zip(parts, devices, strict=True)):
        first, stop = span
        args = (job, query_texts(queries[first:stop], "concat"), products, block, shard_path, span, device)
        workers.append(ctx.Process(target=score_epoch_shard, args=args, name=f"modernbert-shard-{shard:02d}"))
    started = []
    try:
        for worker in workers:
            worker.start()
            started.append(worker)
        pending = {worker.sentinel: worker for worker in started}
        while pending:
            for ready in wait(list(pending)):
                worker = pending.pop(ready)
                worker.join()
                if worker.exitcode != 0:
                    raise RuntimeError(f"{worker.name} failed with exit code {worker.exitcode}; see its log")
    finally:
        for worker in started:
            if worker.is_alive():
                worker.terminate()
            worker.join()
    first_receipt = read_json(parts[0][2].with_suffix(".json"))
    return merge_epoch_logits(job, parts, path, first_receipt["tokenizer_sha256"])


def score_overlap_probes(config, args, retrieval, spec, cache, device, output, runtime):
    """Score held-out development probes made from part of each query's reviews.

    The GPU half of the ModernBERT overlap simulation. Candidates use the test pipeline
    (Stage 1 epoch 5 MaxSim + BM25 RRF), computed from the probe reviews alone. The remaining
    reviews become references in `reranker.overlap_split`, which re-derives the same split.
    """
    options = read_json(resolve(args.probe_config))
    count = options["probe_reviews"]
    if not 3 <= count <= 4:
        raise ValueError("Stage 1 averages the top three reviews, so a probe keeps three or four of five")
    scoring = config["scoring"]
    amp(device, scoring["precision"])
    epoch = args.epoch
    folder, train_summary = training_run(config, args, retrieval, spec, epoch=epoch)
    query_rows = retrieval.valid
    catalog = np.arange(len(retrieval.data.catalog))
    if args.smoke:
        query_rows = query_rows[:2 * config["smoke"]["development_per_half"]]
        catalog = np.union1d(np.arange(config["smoke"]["catalog"]), retrieval.gold[query_rows])
    dense_depth = min(len(catalog), retrieval.fusion["dense_depth"])
    lexical_depth = min(len(catalog), retrieval.fusion["bm25_depth"])
    depth = options["depth"] if args.top_k is None else args.top_k
    if not 10 <= depth <= dense_depth:
        raise ValueError(f"Probe candidate depth must be between 10 and {dense_depth}")
    orders = review_orders(len(retrieval.data.train), options["seed"])[query_rows, :count]
    probes = [take_reviews(retrieval.data.train[q], order) for q, order in zip(query_rows, orders, strict=True)]
    receipt = {"mode": "score-overlap-probes", "model": spec, "retrieval": retrieval.identity,
               "probe": {"seed": options["seed"], "probe_reviews": count}, "query_rows": query_rows.tolist(),
               "catalog_rows": fingerprint(catalog.tolist()), "depth": depth, "epoch": epoch,
               "train_summary_sha256": file_sha256(folder / "summary.json"), "scoring": scoring,
               "runtime": runtime, "catalog_device": args.catalog_device,
               "retrieval_evaluation": retrieval.stage1["evaluation"], "smoke": args.smoke}
    policy = load_policy(args.stage2_rrf_config) if args.stage2_rrf_config else None
    if policy:
        receipt["stage2_rrf"] = policy
        weights, stage2_receipt = stage2_weights(retrieval, policy)
    run_folder(output, receipt, args.resume)
    identity = fingerprint(receipt)
    # MaxSim encodes five reviews per query. Pad with repeats and aggregate only the probe reviews.
    padded = [{"reviews": [p["reviews"][j % count] for j in range(5)]} for p in probes]
    data = SimpleNamespace(catalog=[retrieval.data.catalog[i] for i in catalog], queries=padded,
                           taxonomy=retrieval.data.taxonomy)
    dense = rank_maxsim(args, data, device, retrieval.stage1, retrieval.checkpoints[5][0], dense_depth,
                        output / "probe_dense_ranks.npz", identity, reviews_used=count)
    lexical, _ = rank_bm25(data.catalog, probes, retrieval.policy, lexical_depth,
                           output / "probe_bm25_ranks.npz", identity)
    if policy:
        stage2 = rank_maxsim(args, data, device, retrieval.stage1, weights, dense_depth,
                             output / "probe_stage2_ranks.npz", identity, reviews_used=count,
                             full_finetuning=stage2_receipt.get("encoder_mode") == "full")
        ranked = stage2_candidates(dense, lexical, stage2, depth, policy)
    else:
        ranked = retrieval.fuse(dense, lexical, depth)
    rows = catalog[ranked].astype(np.int32)
    candidate_path = output / "probe_candidates.npz"
    atomic_npz(candidate_path, identity=identity, rows=rows, query_rows=query_rows, probe_reviews=orders)
    path = output / f"probe_epoch_{epoch:02d}_logits.npz"
    devices = runtime.get("score_devices")
    if devices:
        torch.cuda.empty_cache()
        job = {"spec": spec, "cache": cache, "offline": args.offline, "folder": folder, "train_summary": train_summary,
               "epoch": epoch, "scoring": scoring, "identity": identity, "seed": config["seed"],
               "threads": max(1, args.cpu_threads // len(devices))}
        products = [product_text(row, retrieval.stage1["product_fields"]) for row in retrieval.data.catalog]
        logits, sha, tokenizer_hashes = parallel_epoch_logits(job, probes, rows, products, path, devices)
    else:
        model, tokenizer = load_model(spec, cache, device, args.offline)
        tokenizer_hashes = tokenizer_files(tokenizer)
        scorer = scorer_for(model, tokenizer, probes, retrieval, spec, device, scoring)
        sha = load_epoch(model, folder, train_summary, epoch)
        logits = scorer.matrix(rows, path, [identity, sha, tokenizer_hashes])
    gold = retrieval.gold[query_rows]
    ranked = np.take_along_axis(rows, np.argsort(-logits, axis=1, kind="stable"), axis=1)
    save_json(output / "summary.json", {
        "identity": identity, "status": "complete", "queries": len(rows), "depth": depth, "probe_reviews": count,
        "epoch": epoch, "checkpoint_sha256": sha, "tokenizer_sha256": tokenizer_hashes,
        "candidate_recall": float(np.any(rows == gold[:, None], axis=1).mean()),
        "rrf_recall@10": float(np.any(rows[:, :10] == gold[:, None], axis=1).mean()),
        "metrics": rank_metrics(gold_ranks(ranked, gold), max_cutoff=10),
        "artifact_sha256": {p.name: file_sha256(p) for p in (candidate_path, path)},
    })
    log("modernbert_overlap_probes_scored", queries=len(rows), depth=depth, file=path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("mine", "train", "score-overlap-probes"))
    parser.add_argument("--config", default="configs/modernbert_finetune.json")
    parser.add_argument("--probe-config", default="configs/modernbert_overlap_probe.json",
                        help="Review split and candidate depth for score-overlap-probes")
    parser.add_argument("--stage2-rrf-config", help="Additional Contriever Stage 2 fusion for score-overlap-probes")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mining-run")
    parser.add_argument("--train-run")
    parser.add_argument("--top-k", type=int, help="RRF candidates per probe query")
    parser.add_argument("--epoch", type=int, help="Checkpoint epoch for probe scoring")
    parser.add_argument("--score-gpus", type=int, nargs="+", help="Visible CUDA indices for parallel probe scoring")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("float32", "bfloat16"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--encode-batch", type=int)
    parser.add_argument("--catalog-device", choices=("gpu", "cpu"))
    parser.add_argument("--contriever-cache-dir")
    microbatch = parser.add_mutually_exclusive_group()
    microbatch.add_argument("--microbatch-queries", type=int)
    microbatch.add_argument("--auto-microbatch", action="store_true",
                            help="Select the fastest fitting training microbatch with brief CUDA trials")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    required = {"train": ("mining_run",), "score-overlap-probes": ("train_run", "epoch")}
    if any(not getattr(args, key) for key in required.get(args.mode, ())):
        parser.error(f"{args.mode} requires " + " and ".join("--" + key.replace("_", "-")
                                                            for key in required[args.mode]))
    if args.stage2_rrf_config and args.mode != "score-overlap-probes":
        parser.error("--stage2-rrf-config requires score-overlap-probes")
    if (args.top_k is not None or args.epoch is not None) and args.mode != "score-overlap-probes":
        parser.error("--top-k and --epoch require score-overlap-probes")
    if args.score_gpus and (args.mode != "score-overlap-probes" or len(set(args.score_gpus)) != len(args.score_gpus)
                            or min(args.score_gpus) < 0 or max(args.score_gpus) >= torch.cuda.device_count()):
        parser.error("--score-gpus requires distinct visible CUDA indices in score-overlap-probes mode")
    if any(value is not None and value < 1 for value in
           (args.cpu_threads, args.encode_batch, args.microbatch_queries, args.batch_size, args.epoch)):
        parser.error("Batch sizes, threads and epochs must be positive")
    device = torch.device(args.device)
    if (device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available()
            or device.type == "cpu" and args.catalog_device == "gpu"):
        parser.error("Choose an available CPU/CUDA device and compatible catalog placement")
    if args.auto_microbatch and (args.mode != "train" or device.type != "cuda"):
        parser.error("--auto-microbatch requires train on CUDA")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if args.offline:
        # Contriever uses the shared Transformers loader without an offline argument.
        import huggingface_hub.constants
        huggingface_hub.constants.HF_HUB_OFFLINE = True
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    config = settings_for(read_json(resolve(args.config)), args)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    runtime = {"device": str(device), "name": device_name, "torch": str(torch.__version__),
               "transformers": transformers.__version__, "threads": args.cpu_threads}
    if args.score_gpus:
        runtime["score_devices"] = [f"cuda:{i}" for i in args.score_gpus]
        runtime["score_device_names"] = [torch.cuda.get_device_name(i) for i in args.score_gpus]
        if args.stage2_rrf_config:
            runtime["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    seed_runtime(config["seed"], args.cpu_threads)
    verify_originals()
    output = run_directory(args.run_id)
    retrieval = Retrieval(config)
    log("modernbert_inputs_verified", mode=args.mode, catalog=len(retrieval.data.catalog),
        train_queries=len(retrieval.train), development_queries=len(retrieval.valid))
    if args.encode_batch:
        retrieval.stage1["evaluation"]["encode_batch"] = args.encode_batch
    if args.contriever_cache_dir:
        retrieval.stage1["cache_dir"] = args.contriever_cache_dir
    with lock_run(output):
        if args.mode == "mine":
            retrieval.mine(config, args, device, output, runtime)
        else:
            spec, cache = model_settings(config)
            action = train if args.mode == "train" else score_overlap_probes
            action(config, args, retrieval, spec, cache, device, output, runtime)
