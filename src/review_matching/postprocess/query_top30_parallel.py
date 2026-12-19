"""Score independent QQ review rotations in separate processes."""

from multiprocessing import get_context
from multiprocessing.connection import wait

import numpy as np

from ..common.io import resolve
from ..common.runs import lock_run, log
from .query_top30_full import (
    export, output_lock, read_full_plan, read_rotation, score_rotation, scoring_settings,
)
from .query_top30_pilot import ROTATIONS, load_scorer, scoring_checkpoint


def rotation_path(output, rotation):
    return output / f"rotation_{rotation:02d}.npz"


def pending_assignments(output, plan, settings, workers):
    pending = []
    for rotation in range(1, ROTATIONS + 1):
        cached = read_rotation(rotation_path(output, rotation), {**settings, "rotation": rotation}, plan["pairs"])
        if cached is not None:
            log("qq_full_rotation_reused", rotation=rotation, pairs=plan["pairs"])
        elif rotation == 1:
            raise ValueError("The validated first rotation cache is required for this experiment")
        else:
            pending.append(rotation)
    return [pending[i::workers] for i in range(min(len(pending), workers))]


def score_worker(args, device_index, rotations):
    import torch

    folder, output = resolve(args.plan), resolve(args.output)
    plan, arrays = read_full_plan(folder)
    settings = scoring_settings(plan, args.device, args.precision)
    device = torch.device("cuda", device_index) if args.device == "cuda" else torch.device("cpu")
    log("qq_parallel_worker_start", device=str(device), rotations=rotations)
    verified = scoring_checkpoint(resolve(args.train_run), plan)
    model, pairs = load_scorer(folder, arrays["orders"], plan, args, device, verified)
    for rotation in rotations:
        cache = rotation_path(output, rotation)
        score_rotation(rotation - 1, cache, plan, arrays, {**settings, "rotation": rotation},
                       model, pairs, device, args.precision)


def run_workers(args, assignments):
    context = get_context("spawn")
    processes = {}
    try:
        for index, rotations in enumerate(assignments):
            worker = context.Process(target=score_worker, args=(args, index, rotations), name=f"qq-worker-{index}")
            worker.start()
            processes[worker.sentinel] = worker
        active = set(processes)
        while active:
            for sentinel in wait(active):
                worker = processes[sentinel]
                worker.join()
                if worker.exitcode != 0:
                    raise RuntimeError(f"{worker.name} exited with status {worker.exitcode}. Keep the rotation caches to resume.")
                active.remove(sentinel)
    finally:
        for worker in processes.values():
            if worker.is_alive():
                worker.terminate()
            worker.join()


def score_parallel(args):
    import torch

    folder, output = resolve(args.plan), resolve(args.output)
    plan, arrays = read_full_plan(folder)
    if not plan["smoke"] and (args.device, args.precision, args.workers) != ("cuda", "float16", 2):
        raise ValueError("Use the two-GPU FP16 settings for this run")
    if args.device == "cuda" and torch.cuda.device_count() < args.workers:
        raise RuntimeError("Select GPU T4 x2 in the Kaggle notebook settings")
    settings = scoring_settings(plan, args.device, args.precision)
    with lock_run(output_lock(output)):
        output.mkdir(parents=True, exist_ok=True)
        assignments = pending_assignments(output, plan, settings, args.workers)
        if assignments:
            run_workers(args, assignments)
        receipts = []
        logit_sum = np.zeros(plan["pairs"], dtype=np.float64)
        for rotation in range(1, ROTATIONS + 1):
            cached = read_rotation(rotation_path(output, rotation), {**settings, "rotation": rotation}, plan["pairs"])
            if cached is None:
                raise FileNotFoundError(f"Scoring did not finish for rotation {rotation}")
            logits, receipt = cached
            if rotation == 1:
                first = logits.astype(np.float64)
            logit_sum += logits
            receipts.append(receipt)
        export(folder, output, plan, arrays, logit_sum/ROTATIONS, ROTATIONS, receipts, first_rotation=first)
