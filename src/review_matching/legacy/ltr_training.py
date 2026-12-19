"""GPU ranking-head training with epoch-boundary resume."""

import gc
import math
import os
import time

import numpy as np
import torch

from .dense_experiment import write_json
from .ltr_data import FEATURE_NAMES, metrics, prediction_ranks
from .ltr_models import BatchStore, RankingHead, fit_standardizer, ranking_loss


def seed_runtime(seed, threads):
    # Must be set before the first CUDA BLAS operation for deterministic kernels.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def precision_settings(device, requested):
    if device.type == "cpu":
        if requested not in ("auto", "float32"):
            raise ValueError("CPU smoke training uses float32")
        return torch.float32
    if requested == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    mapping = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    if requested not in mapping:
        raise ValueError("Unknown precision")
    if requested == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("Requested bfloat16 is unavailable")
    return mapping[requested]


def autocast(device, dtype):
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32)


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def rng_state():
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    torch.set_rng_state(state["cpu"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def probe_batch_size(model, store, queries, config, dtype):
    """Benchmark real forward/backward/AdamW, then discard ALL probe updates.

    Effective batch stays fixed; this chooses only the execution microbatch.
    Probes use the longest candidate groups to avoid an optimistic memory fit.
    """
    effective = config["effective_batch_queries"]
    if store.device.type != "cuda" or not config["autotune"]:
        return min(config["microbatch_queries"], effective), []
    saved_rng = rng_state()
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    worst = np.asarray(queries)[np.argsort(np.diff(store.cache.offsets)[queries])[::-1]]
    trials = []
    for size in config["batch_candidates"]:
        if size > effective:
            continue
        optimizer = batch = loss = scores = None
        try:
            model.load_state_dict(initial)
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
            scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
            selected = np.resize(worst, size)
            # Use the FULL pool for memory probes: validation is not sampled.
            torch.cuda.reset_peak_memory_stats(store.device)
            torch.cuda.synchronize(store.device)
            elapsed = 0.
            for repeat in range(config["probe_steps"] + 1):
                tick = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                batch, targets, mask = store.batch(selected)
                with autocast(store.device, dtype):
                    scores = model(**batch)
                    loss = ranking_loss(scores, targets, mask, config["loss"], config["loss_cutoff"], config["temperature"])
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                torch.cuda.synchronize(store.device)
                if repeat:
                    elapsed += time.perf_counter() - tick
            peak = torch.cuda.max_memory_reserved(store.device)
            free, total = torch.cuda.mem_get_info(store.device)
            occupied_other = total - free - torch.cuda.memory_reserved(store.device)
            safe = peak + max(0, occupied_other) <= total * config["memory_limit_fraction"]
            trials.append({"queries": size, "queries_per_second": size * config["probe_steps"] / elapsed,
                           "peak_reserved_bytes": peak, "safe": safe})
        except torch.cuda.OutOfMemoryError:
            trials.append({"queries": size, "oom": True, "safe": False})
        finally:
            optimizer = batch = scores = loss = None
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
    model.load_state_dict(initial)
    restore_rng(saved_rng)
    eligible = [x for x in trials if x["safe"]]
    if not eligible:
        raise RuntimeError("No safe GPU microbatch: reduce batch_candidates or set residency=cpu")
    return max(eligible, key=lambda x: x["queries_per_second"])["queries"], trials


def predict_head(model, store, queries, microbatch, dtype):
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(queries), microbatch):
            batch, _, mask = store.batch(queries[start:start + microbatch])
            with autocast(store.device, dtype):
                values = model(**batch)
            selected = values.float()[mask]
            if not torch.isfinite(selected).all():
                raise FloatingPointError("Non-finite inference scores")
            scores.append(selected.cpu().numpy())
    return np.concatenate(scores)


def train_head(cache, train, valid, config, seed, folder, identity, resume=False, epochs=None):
    seed_runtime(seed, config["cpu_threads"])
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if config["device"] == "auto" else config["device"])
    dtype = precision_settings(device, config["precision"])
    train = np.asarray(train, np.int64)
    covered = train[cache.targets[train] >= 0]
    if not len(covered):
        raise ValueError("No retrieved training positives")
    store = BatchStore(cache, device, config["residency"], config["resident_memory_fraction"], config["head"] == "interaction")
    last_path = folder / "last.pt"
    checkpoint = torch.load(last_path, map_location="cpu", weights_only=True) if resume and last_path.exists() else None
    if checkpoint is not None and checkpoint["identity"] != identity:
        raise ValueError("Resume inputs/config/split differ from checkpoint")
    mean, scale = fit_standardizer(cache, covered) if checkpoint is None else (None, None)
    model = RankingHead(len(FEATURE_NAMES), cache.products.shape[1], config, mean, scale).to(device)
    if checkpoint is None:
        microbatch, probes = probe_batch_size(model, store, covered, config, dtype)
    else:
        microbatch, probes = checkpoint["microbatch"], checkpoint["probes"]
    effective = config["effective_batch_queries"]
    maximum_epochs = epochs or config["epochs"]
    steps_per_epoch = math.ceil(len(covered) / effective)
    total_steps = maximum_epochs * steps_per_epoch
    warmup = round(total_steps * config["warmup_fraction"])

    def multiplier(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
    first, best, best_epoch, bad_epochs, history = 0, -1., 0, 0, []
    if checkpoint is not None:
        if checkpoint["maximum_epochs"] != maximum_epochs or checkpoint["precision"] != str(dtype):
            raise ValueError("Resume requires unchanged schedule and precision")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_rng(checkpoint["rng"])
        first, best, best_epoch = checkpoint["epoch"] + 1, checkpoint["best"], checkpoint["best_epoch"]
        bad_epochs, history = checkpoint["bad_epochs"], checkpoint["history"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(first, maximum_epochs):
        if valid is not None and bad_epochs >= config["patience"]:
            break
        model.train()
        # Epoch-keyed sampling/shuffle plus saved torch RNG makes restart exact.
        rng = np.random.default_rng(seed + epoch * 1009)
        order = rng.permutation(covered)
        loss_sum, seen, pairs = 0., 0, 0
        tick = time.perf_counter()
        for start in range(0, len(order), effective):
            group = order[start:start + effective]
            optimizer.zero_grad(set_to_none=True)
            for begin in range(0, len(group), microbatch):
                selected = group[begin:begin + microbatch]
                batch, targets, mask = store.batch(selected, config["negatives"], config["hard_fraction"], rng)
                with autocast(device, dtype):
                    scores = model(**batch)
                    loss = ranking_loss(scores, targets, mask, config["loss"], config["loss_cutoff"], config["temperature"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite ranking loss")
                scaler.scale(loss * len(selected) / len(group)).backward()
                loss_sum += float(loss.detach()) * len(selected)
                seen += len(selected)
                pairs += int(mask.sum())
            scaler.unscale_(optimizer)
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Non-finite ranking gradient")
            # No implicit clipping or stabilization changes to the objective.
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        elapsed = time.perf_counter() - tick
        record = {"epoch": epoch + 1, "train_loss": loss_sum / seen, "train_seconds": elapsed,
                  "queries_per_second": seen / elapsed, "pairs_per_second": pairs / elapsed,
                  "learning_rate": optimizer.param_groups[0]["lr"]}
        if valid is not None:
            values = predict_head(model, store, np.asarray(valid), microbatch, dtype)
            ranks, _ = prediction_ranks(cache, valid, values)
            record["validation"] = metrics(ranks)
            score = record["validation"]["recall@10"]
        else:
            score = float(epoch + 1)  # Fixed-epoch full-data refit, no label-free test selection.
        improved = score > best
        if improved:
            best, best_epoch, bad_epochs = score, epoch + 1, 0
        else:
            bad_epochs += 1
        history.append(record)
        state = {"identity": identity, "config": config, "epoch": epoch, "maximum_epochs": maximum_epochs,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "rng": rng_state(), "best": best, "best_epoch": best_epoch,
                 "bad_epochs": bad_epochs, "history": history, "microbatch": microbatch, "probes": probes,
                 "precision": str(dtype), "embedding_dim": cache.products.shape[1]}
        if improved:
            atomic_checkpoint(folder / "best.pt", state)
        atomic_checkpoint(last_path, state)
        write_json(folder / "history.json", history)
        print(__import__("json").dumps({"stage": "head_training", **record}), flush=True)
    result = {"best_epoch": best_epoch, "epochs_completed": len(history), "train_queries": len(covered),
              "excluded_candidate_misses": len(train) - len(covered), "microbatch_queries": microbatch,
              "effective_batch_queries": effective, "precision": str(dtype), "device": str(device),
              "residency": store.residency, "probes": probes, "seconds_this_invocation": time.perf_counter() - started,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
              "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None}
    write_json(folder / "training.json", result)
    del store, model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def predict_mlp(cache, queries, folder, config):
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if config["device"] == "auto" else config["device"])
    dtype = precision_settings(device, config["precision"])
    model = RankingHead(len(FEATURE_NAMES), cache.products.shape[1], checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    store = BatchStore(cache, device, config["residency"], config["resident_memory_fraction"], config["head"] == "interaction")
    scores = predict_head(model, store, np.asarray(queries), checkpoint["microbatch"], dtype)
    del model, store
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scores

# Backward-compatible imports; LightGBM itself is imported only by CPU functions.
from .ltr_lambdamart import train_lambdamart, predict_lambdamart
