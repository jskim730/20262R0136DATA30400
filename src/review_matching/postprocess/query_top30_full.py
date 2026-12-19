"""Resume full-test QQ scoring by rotation and export a verified submission."""

from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter

import numpy as np

from ..common.io import atomic_npz, check_hashes, file_sha256, fingerprint, read_json, resolve, save_json
from ..common.runs import lock_run, log
from ..common.submission import write_submission
from .query_top30_pilot import apply_logits, difference, load_plan, load_scorer, scoring_checkpoint


BATCH_SIZE = 16
MAX_BATCH_TOKENS = 8192
BLOCK_SIZE = 2048
SAVE_EVERY_BLOCKS = 4


def read_rotation(cache, identity, count):
    receipt_path = cache.with_suffix(".json")
    if not receipt_path.exists():
        return None
    receipt = read_json(receipt_path)
    if receipt["identity"] != identity or receipt["pairs"] != count:
        raise ValueError(f"{cache.name} belongs to another plan, checkpoint, rotation, or scoring configuration")
    check_hashes(cache.parent, {cache.name: receipt["sha256"]})
    with np.load(cache, allow_pickle=False) as saved:
        logits = saved["logits"]
        if (saved["identity"].item() != fingerprint(identity) or logits.shape != (count,)
                or logits.dtype != np.float32 or not np.isfinite(logits).all()):
            raise ValueError(f"Invalid completed QQ scores in {cache.name}")
    return logits, receipt


def score_rotation(rotation, cache, plan, arrays, identity, model, pairs, device, precision):
    from ..reranker.query_eval_scoring import score_block

    count = plan["pairs"]
    partial = cache.with_name(cache.stem + "_progress.npz")
    cursor, elapsed = 0, 0.
    logits = np.full(count, np.nan, dtype=np.float32)
    identifier = fingerprint(identity)
    if partial.exists():
        with np.load(partial, allow_pickle=False) as saved:
            cursor, elapsed, logits = int(saved["done"]), float(saved["seconds"]), saved["logits"]
            if (saved["identity"].item() != identifier or not 0 <= cursor <= count
                    or (cursor < count and cursor % BLOCK_SIZE)
                    or logits.shape != (count,) or logits.dtype != np.float32
                    or not np.isfinite(logits[:cursor]).all() or not np.isfinite(elapsed) or elapsed < 0):
                raise ValueError(f"Invalid scoring progress in {partial.name}")
        log("qq_full_resumed", rotation=rotation+1, done=cursor, pairs=count)
    order = np.roll(arrays["orders"], -rotation, axis=1)
    for start in range(cursor, count, BLOCK_SIZE):
        stop = min(start + BLOCK_SIZE, count)
        started = perf_counter()
        logits[start:stop] = score_block(
            model, pairs, arrays["pair_query"][start:stop], arrays["pair_ref"][start:stop],
            order, BATCH_SIZE, MAX_BATCH_TOKENS, device, precision,
        )
        elapsed += perf_counter() - started
        if stop == count or stop % (BLOCK_SIZE * SAVE_EVERY_BLOCKS) == 0:
            atomic_npz(partial, logits=logits, done=stop, seconds=elapsed, identity=identifier)
            log("qq_full_progress", rotation=rotation+1, done=stop, pairs=count,
                elapsed_minutes=round(elapsed/60, 2), remaining_minutes=round((count-stop)*elapsed/stop/60, 1))
    atomic_npz(cache, logits=logits, identity=identifier)
    receipt = {"identity": identity, "pairs": count, "seconds": elapsed, "sha256": file_sha256(cache)}
    save_json(cache.with_suffix(".json"), receipt)
    partial.unlink(missing_ok=True)
    log("qq_full_rotation_complete", rotation=rotation+1, pairs=count, minutes=round(elapsed/60, 2))
    return logits, receipt


def export(folder, output, plan, arrays, logits, rotations, receipts, *, first_rotation=None):
    with np.load(folder / "submission_ids.npz", allow_pickle=False) as ids:
        query_ids, catalog_ids = ids["query_ids"].tolist(), ids["catalog_ids"].tolist()
    if (len(query_ids) != plan["queries"] or len(set(query_ids)) != len(query_ids)
            or len(catalog_ids) != len(arrays["other_mass"]) or len(set(catalog_ids)) != len(catalog_ids)
            or np.any(arrays["other_mass"])):
        raise ValueError("Expected the complete query and catalog ID lists and zero external mass")
    ranked = apply_logits(plan, arrays, logits)
    suffix = "1rotation" if rotations == 1 else "5rotations"
    name = f"r2full_top500_qq_top30_{suffix}.csv"
    with TemporaryDirectory(dir=output) as scratch:
        staged = Path(scratch) / name
        validation = write_submission(staged, query_ids, catalog_ids, ranked)
        summary = {
            "submission": name, "submission_sha256": file_sha256(staged), "validation": validation,
            "plan_identity": fingerprint(plan), "query_count": len(query_ids),
            "candidate_depth": plan["candidate_depth"], "candidate_source": plan["candidate_source"],
            "baseline_csv_sha256": plan["baseline_csv_sha256"],
            "column_strength": plan["column_strength"], "qq_target_depth": plan["top_depth"],
            "qq_checkpoint_sha256": plan["qq_checkpoint_sha256"], "qq_rotations": rotations,
            "score_cache": [{"file": f"rotation_{i:02d}.npz", "sha256": r["sha256"]}
                            for i, r in enumerate(receipts, start=1)],
            "vs_baseline": difference(ranked, arrays["baseline_top10"]),
        }
        if first_rotation is not None:
            summary["vs_one_rotation"] = difference(ranked, apply_logits(plan, arrays, first_rotation))
        staged.replace(output / name)
        save_json(output / f"submission_{suffix}.json", summary)
    log("qq_full_submission_ready", file=str(output / name), queries=len(query_ids),
        sha256=summary["submission_sha256"])


def read_full_plan(folder):
    plan, arrays = load_plan(folder)
    if (plan.get("scope") != "full_test" or "submission_ids.npz" not in plan["hashes"]
            or (not plan["smoke"] and (plan["queries"], plan["candidate_depth"]) != (19858, 500))):
        raise ValueError("Use the packaged full-test plan")
    return plan, arrays


def scoring_settings(plan, device, precision):
    return {
        "schema": 1, "plan_identity": fingerprint(plan), "qq_checkpoint_sha256": plan["qq_checkpoint_sha256"],
        "qq_train_identity": plan["qq_train_identity"], "qq_epoch": plan["qq_epoch"],
        "precision": precision, "device": device,
        "batch_size": BATCH_SIZE, "max_batch_tokens": MAX_BATCH_TOKENS, "block_size": BLOCK_SIZE,
    }


def output_lock(output):
    return Path(gettempdir()) / "qq-top30-full-locks" / fingerprint(str(output.resolve()))


def score_and_export(args):
    import torch

    folder, output = resolve(args.plan), resolve(args.output)
    plan, arrays = read_full_plan(folder)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab")
    if device.type == "cpu" and args.precision != "float32":
        raise ValueError("CPU scoring requires float32")
    settings = scoring_settings(plan, args.device, args.precision)
    with lock_run(output_lock(output)):
        output.mkdir(parents=True, exist_ok=True)
        scorer = None
        receipts = []
        logit_sum = np.zeros(plan["pairs"], dtype=np.float64)
        for rotation in range(args.rotations):
            identity = {**settings, "rotation": rotation+1}
            cache = output / f"rotation_{rotation+1:02d}.npz"
            cached = read_rotation(cache, identity, plan["pairs"])
            if cached is None:
                if scorer is None:
                    verified = scoring_checkpoint(resolve(args.train_run), plan)
                    scorer = load_scorer(folder, arrays["orders"], plan, args, device, verified)
                cached = score_rotation(rotation, cache, plan, arrays, identity, *scorer, device, args.precision)
            else:
                log("qq_full_rotation_reused", rotation=rotation+1, pairs=plan["pairs"])
            logits, receipt = cached
            logit_sum += logits
            receipts.append(receipt)
        export(folder, output, plan, arrays, logit_sum/args.rotations, args.rotations, receipts)

