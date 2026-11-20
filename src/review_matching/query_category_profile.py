"""Bounded query-training throughput/VRAM probes without model checkpoint writes."""

from copy import deepcopy
import gc
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import category_hierarchy as cp
from . import query_category_ssl as qc


DEFAULT_TRIALS = ((2, True), (4, True), (2, False), (4, False), (8, True))


def _update(model, tokenizer, tokens, rows, data, config, optimizer, scheduler, scaler, device, dtype):
    """Same query-weighted accumulation, FP32 loss, AMP and gradient checks as training."""
    optimizer.zero_grad(set_to_none=True)
    batch = config["training"]["microbatch"]
    for start in range(0, len(rows), batch):
        selected = rows[start:start + batch]
        values = qc.forward_rows(model, tokenizer, tokens, selected, device, dtype)
        targets = torch.as_tensor(data.labels[selected], device=device)
        loss = model.category.loss(values, targets, config["loss"])[0]
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite profiling loss")
        scaler.scale(loss * (len(selected) / len(rows))).backward()
    scaler.unscale_(optimizer)
    norms = {key: cp.gradient_norm(model, key + ".") for key in ("backbone", "category")}
    finite = all(math.isfinite(n) and n > 0 for n in norms.values())
    if not finite and not scaler.is_enabled():
        raise FloatingPointError("Non-finite/zero profiling gradient")
    before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    success = scaler.get_scale() >= before
    if success:
        scheduler.step()
    return finite and success


def _trial(data, config, rows, cache_dir, device_name, updates):
    t = config["training"]
    cp.seed_runtime(config["seed"], t["cpu_threads"])
    device = torch.device(device_name)
    dtype = cp.resolve_dtype(device, t["precision"])
    model, tokenizer = qc.build_model(data, config, device, cache_dir)
    model.train()
    tokens, _ = qc.tokenize_queries(tokenizer, data, rows, config["model"])
    # Every review is padded to the configured maximum during the memory probe.
    # Padding keeps the real attention masks and targets; no text is generated.
    worst = {}
    for row in rows:
        worst[int(row)] = []
        for record in tokens[int(row)]:
            padded = {key: list(values) for key, values in record.items()}
            missing = config["model"]["max_length"] - len(padded["input_ids"])
            padded["input_ids"] += [tokenizer.pad_token_id] * missing
            padded["attention_mask"] += [0] * missing
            worst[int(row)].append(padded)
    optimizer = cp.optimizer_for(model, t)
    total = math.ceil(len(data.split["train"]) / t["effective_batch"]) * t["epochs"]
    scheduler = cp.scheduler_for(optimizer, total, t["warmup_fraction"])
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    # Initialize Adam states at maximum sequence length, and include optimizer
    # temporary allocations in the measured peak. Failed FP16 steps don't qualify.
    for attempt in range(3):
        if _update(model, tokenizer, worst, rows, data, config, optimizer, scheduler, scaler, device, dtype):
            break
    else:
        raise FloatingPointError("No finite maximum-length warmup update")
    durations = []
    for _ in range(updates):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        success = _update(model, tokenizer, tokens, rows, data, config, optimizer, scheduler, scaler, device, dtype)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        durations.append(time.perf_counter() - started)
        if not success:
            raise FloatingPointError("FP16 skipped a measured profiling update")
    seconds = float(np.mean(durations))
    return {"status": "ok", "seconds_per_update": seconds, "queries_per_second": len(rows) / seconds,
            "measured_update_seconds": durations, "measured_updates": updates,
            "worst_length": config["model"]["max_length"], "precision": str(dtype),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
            "projected_supervised_hours_excluding_validation_and_saving": total * seconds / 3600}


def profile_settings(data, config, output, cache_dir, device_name="cuda", updates=2,
                     trials=DEFAULT_TRIALS, reserve_gib=1.):
    """Select throughput on identical train queries, with an explicit VRAM reserve.

    Each candidate is independently initialized from the same pretrained model.
    Probe weights/optimizer states are discarded. Training artifacts are untouched.
    """
    qc.validate_config(config)
    if type(updates) is not int or updates < 1 or not math.isfinite(reserve_gib) or reserve_gib < 0:
        raise ValueError("Invalid profile duration or VRAM reserve")
    if not trials or any(type(batch) is not int or batch < 1 or config["training"]["effective_batch"] % batch
                         or type(checkpointing) is not bool for batch, checkpointing in trials):
        raise ValueError("Each profile microbatch must divide effective_batch")
    output = Path(output)
    selected_path = output.with_name(output.stem + "_config.json")
    if output.exists() or selected_path.exists():
        raise FileExistsError("Use a fresh profile output name")
    if len(data.split["train"]) < config["training"]["effective_batch"]:
        raise ValueError("Need at least one full effective batch of labeled train queries")
    rows = np.random.default_rng(config["seed"]).permutation(data.split["train"])[:config["training"]["effective_batch"]]
    device = torch.device(device_name)
    total_memory = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None
    record = {"status": "running", "bundle_sha256": data.identity, "config": config, "train_rows": rows.tolist(),
              "device": device_name, "gpu": torch.cuda.get_device_name(device) if total_memory else None,
              "device_total_bytes": total_memory, "reserve_gib": reserve_gib, "trials": [],
              "scope": "Training throughput only; not validation accuracy. No model checkpoint is saved. "
                       "Timing excludes model loading and disk writes. VRAM includes max-length optimizer warmup."}
    output.parent.mkdir(parents=True, exist_ok=True)
    cp.write_json(output, record)
    for batch, checkpointing in trials:
        candidate = deepcopy(config)
        candidate["training"].update(microbatch=batch, gradient_checkpointing=checkpointing)
        print(f"PROFILE microbatch={batch}, gradient_checkpointing={checkpointing}: "
              f"max-length warmup + {updates} measured updates", flush=True)
        result = {"microbatch": batch, "gradient_checkpointing": checkpointing}
        try:
            result.update(_trial(data, candidate, rows, cache_dir, device_name, updates))
        except torch.cuda.OutOfMemoryError:
            result["status"] = "oom"
        except FloatingPointError as exc:
            result.update(status="invalid_gradient_or_fp16_skip", reason=str(exc))
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if result["status"] == "ok":
            result["within_reserve"] = total_memory is None or result["peak_reserved_bytes"] <= total_memory - reserve_gib * 2**30
            peak = f"{result['peak_reserved_bytes'] / 2**30:.2f} GiB" if total_memory else "CPU"
            print(f"PROFILE result: {result['seconds_per_update']:.2f} s/update | "
                  f"peak reserved {peak} | reserve passed={result['within_reserve']}", flush=True)
        else:
            print(f"PROFILE result: {result['status']}", flush=True)
        record["trials"].append(result)
        cp.write_json(output, record)
    eligible = [r for r in record["trials"] if r["status"] == "ok" and r["within_reserve"]]
    if eligible:
        best = min(eligible, key=lambda r: r["seconds_per_update"])
        chosen = deepcopy(config)
        chosen["training"].update(microbatch=best["microbatch"], gradient_checkpointing=best["gradient_checkpointing"])
        cp.write_json(selected_path, chosen)
        record.update(status="complete", selected=best, selected_config=str(selected_path))
    else:
        record.update(status="no_valid_candidate", selected=None, selected_config=None)
    cp.write_json(output, record)
    return record
