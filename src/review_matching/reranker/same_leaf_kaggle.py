"""Score the same fixed pairs with the original and adapted R2 on Kaggle T4 ×2."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
import torch.distributed as dist

from ..common.io import atomic_npz, check_hashes, file_sha256, fingerprint, read_json, save_json
from ..common.runs import lock_run, log, seed_runtime
from .qq_boundary import load_arrays
from .qq_boundary_kaggle import PackedR2, model_at, parallel_scores, score_r2, tokenizer_at


def verified_coordinates(packet, plan):
    data = load_arrays(packet / "coordinates.npz")
    top, bare, reviews = (data[k] for k in ("top30", "bare", "reviews"))
    total_queries = plan["queries"]
    if (top.shape != (total_queries, plan["depth"]) or bare.shape != top.shape or bare.dtype != np.bool_
            or reviews.shape != (total_queries, 3) or len(np.unique(data["query_ids"])) != total_queries
            or np.any((reviews < 0) | (reviews >= 5)) or (np.diff(np.sort(reviews, axis=1), axis=1) == 0).any()
            or (np.diff(np.sort(top, axis=1), axis=1) == 0).any()
            or (top < 0).any() or (top >= len(data["catalog_ids"])).any()):
        raise ValueError("Invalid Top-30 candidate plan or archived review positions")
    q, c = np.where(bare)
    if (len(q) != plan["pairs_per_checkpoint"] or not np.array_equal(q, data["query"])
            or not np.array_equal(c + 1, data["rank"]) or not np.array_equal(top[q, c], data["item"])):
        raise ValueError("Score rows differ from the ordered bare Top-30 pairs")
    return data


def export(args, plan, values, timing, world, run_id, n):
    path = args.output / "test_scores.npz"
    coordinates_sha = plan["hashes"]["coordinates.npz"]
    atomic_npz(path, old=values["old"], new=values["new"], plan_sha256=fingerprint(plan),
               coordinates_sha256=coordinates_sha, identity=run_id, smoke=args.smoke)
    receipt = {"schema": 1, "plan_sha256": fingerprint(plan), "coordinates_sha256": coordinates_sha,
               "scores_sha256": file_sha256(path), "run_identity": run_id, "baseline_sha256": plan["baseline_sha256"],
               "baseline_reported_score": plan["baseline_reported_score"], "checkpoint_sha256": plan["weights"],
               "depth": plan["depth"], "queries_in_plan": plan["queries"], "pairs_per_checkpoint": n,
               "smoke": args.smoke, "world_size": world, "torch": str(torch.__version__), "stages": timing}
    manifest = args.output / "score_receipt.json"
    save_json(manifest, receipt)
    result = args.output / "r2_same_leaf_top30_return.zip"
    temporary = result.with_suffix(".partial")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        for file in (path, manifest, args.packet / "coordinates.npz", args.packet / "plan.json"):
            archive.write(file, file.name)
    temporary.replace(result)
    log("same_leaf_top30_scoring_complete", path=str(result), pairs_per_checkpoint=n, smoke=args.smoke)


def run(args, plan, data, device, rank, world):
    n = min(128, len(data["query"])) if args.smoke else len(data["query"])
    settings = dict(plan["scoring"])
    packed = plan
    if args.cpu:
        settings.update(r2_precision="float32", batch_size=4)
        packed = {**plan, "r2_max_length": min(plan["r2_max_length"], 128)}
    run_id = fingerprint([fingerprint(plan), args.smoke, world, str(torch.__version__), device.type,
                          settings, file_sha256(Path(__file__))])
    encoder = PackedR2(args.packet, tokenizer_at(args.packet), packed)
    values, timing = {}, {}
    durations = args.output / "stage_times.json"
    if rank == 0 and durations.exists():
        saved = read_json(durations)
        if saved["identity"] != run_id:
            raise ValueError("Previous scoring output uses different weights, settings, or GPU count")
        timing = saved["stages"]
    for stage, checkpoint in (("old", args.old), ("new", args.new)):
        started = perf_counter()
        model = model_at(args.packet, checkpoint, plan["weights"][stage], device).eval()

        def batch(first, last):
            specs = [(int(q), int(item), data["reviews"][q], -1, ()) for q, item in
                     zip(data["query"][first:last], data["item"][first:last], strict=True)]
            return score_r2(model, encoder, specs, settings, device)

        if rank == 0:
            log("same_leaf_top30_scoring_start", checkpoint=stage, pairs=n, gpu_workers=world, smoke=args.smoke)
        scores = parallel_scores(args.output, stage, n, plan["block_pairs"], rank, world, [run_id, stage], batch)
        del model
        if rank == 0:
            if scores.shape != (n,) or not np.isfinite(scores).all():
                raise ValueError("Scoring returned missing or nonfinite logits")
            values[stage] = scores
            if stage not in timing:
                timing[stage] = {"seconds_in_finishing_invocation": round(perf_counter()-started, 1), "pairs": n}
            save_json(durations, {"identity": run_id, "stages": timing})
    if rank == 0:
        export(args, plan, values, timing, world, run_id, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--old", required=True, type=Path)
    parser.add_argument("--new", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if not (args.cpu and args.smoke and world == 1) and (args.cpu or world != 2 or torch.cuda.device_count() < 2):
        parser.error("Launch two GPU workers with torch.distributed.run, or use --cpu --smoke locally")
    plan = read_json(args.packet / "plan.json")
    check_hashes(args.packet, plan["hashes"])
    data = verified_coordinates(args.packet, plan)
    device = torch.device("cpu" if args.cpu else f"cuda:{rank}")
    seed_runtime(42, 2)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        with lock_run(args.output) if rank == 0 else nullcontext():
            run(args, plan, data, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
