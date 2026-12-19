"""Run Contriever MaxSim fine-tuning, mining, evaluation and checkpoint resume."""

import argparse
import faulthandler
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .category_hierarchy import capture_rng, gradient_norm, restore_rng, scheduler_for, seed_runtime
from .contriever_maxsim_data import ExperimentData, Tokens, fingerprint, sample_candidates
from .contriever_maxsim_model import Retriever, encode_pooled, frozen_encoder, losses_for_rows, train_losses
from .contriever_maxsim_search import evaluate, frozen_search, metrics, mine
from .dense_experiment import read_json, resolve, write_json
from .encoder_data import file_sha256
from .lora_training import run_directory
from .ltr_training import atomic_checkpoint
from .maxsim_experiment import atomic_npz


def log(stage, **fields):
    print(json.dumps({"stage": stage, **fields}, allow_nan=False), flush=True)


def peak_memory(device):
    if device.type == "cpu":
        return {}
    return {"peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 1)}


def runtime_dtype(device, precision):
    if precision == "auto":
        if device.type == "cpu" or torch.cuda.get_device_capability(device)[0] < 7:
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    dtype = getattr(torch, precision)
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU smoke requires float32 or auto")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("This GPU does not support native BF16")
    return dtype


def validate_config(config):
    if config.get("scoring", "maxsim") not in ("maxsim", "pooled"):
        raise ValueError("Expected scoring to be maxsim or pooled")
    train = config["training"]
    evaluation = config["evaluation"]
    stages = config["curriculum"]
    if (len(stages) != 3 or [s["through_epoch"] for s in stages] != [2, 4, train["max_epochs"]]
            or not 5 <= train["until_epoch"] <= train["max_epochs"]
            or any(sum(s[key] for key in ("random", "bm25", "dense", "same")) != 7 for s in stages)):
        raise ValueError("Expected three curriculum stages with seven negatives each")
    if not 10 <= evaluation["select_k"] <= evaluation["save_k"]:
        raise ValueError("Checkpoint cutoff must be saved by evaluation")
    if min(config["query_length"], config["doc_length"]) < 3:
        raise ValueError("Token limits must accommodate two boundary tokens and content")
    if any(not 1 <= epoch <= train["max_epochs"] for epoch in evaluation["epochs"]):
        raise ValueError("Evaluation epoch outside schedule")
    if min(train["effective_batch"], train["encode_chunk"], train["log_every"], train["checkpoint_every"],
           evaluation["encode_batch"], evaluation["query_batch"], evaluation["doc_tile"],
           evaluation["progress_every"]) < 1:
        raise ValueError("Batch sizes and intervals must be positive")
    if train["precision"] not in {"auto", "float32", "bfloat16", "float16"}:
        raise ValueError("Invalid training precision")


def frozen_results(encoder, tokens, data, config, device, path, identity, *, sync_batches=False):
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["identity"].item() != identity:
                raise ValueError("Frozen pool belongs to another run configuration")
            dense, ranks = saved["dense"], saved["gold_ranks"]
    else:
        dense, ranks = frozen_search(encoder, data, tokens, config, device, log, sync_batches=sync_batches)
        atomic_npz(path, identity=identity, dense=dense, gold_ranks=ranks, query_rows=data.valid)
    return dense, metrics(ranks, config["evaluation"]["select_k"])


def check_frozen_source(source, config, inputs):
    previous = read_json(source / "config.json")
    for field in ("seed", "data_dir", "data_manifest_sha256", "split_sha256", "validation_count",
                  "bm25_run", "model_id", "revision", "product_fields", "query_length", "doc_length",
                  "mining"):
        if previous.get(field) != config[field]:
            raise ValueError(f"Frozen source differs in {field}")
    if previous.get("evaluation", {}).get("select_k") != config["evaluation"]["select_k"]:
        raise ValueError("Frozen source differs in evaluation.select_k")
    if read_json(source / "inputs.json") != inputs:
        raise ValueError("Frozen source differs in inputs.json")


def reuse_frozen(source, path, config, data, identity):
    check_frozen_source(source, config, data.identity)
    origin = source / "frozen.npz"
    source_sha = file_sha256(origin)
    with np.load(origin, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ("dense", "gold_ranks", "query_rows")}
        source_identity = archive["identity"].item()
    dense, ranks, rows = (arrays[key] for key in ("dense", "gold_ranks", "query_rows"))
    if (dense.shape != (len(data.train), config["mining"]["source_depth"])
            or ranks.shape != data.valid.shape or not np.array_equal(rows, data.valid)
            or any(array.dtype.kind not in "iu" for array in arrays.values())
            or np.any((dense < 0) | (dense >= len(data.catalog)))
            or np.any((ranks < 1) | (ranks > len(data.catalog)))):
        raise ValueError("Frozen source arrays do not match the training and validation rows")

    def verify_copy(target):
        with np.load(target, allow_pickle=False) as copy:
            if copy["identity"].item() != identity:
                raise ValueError("Frozen copy identity differs")
            for key, original in arrays.items():
                saved = copy[key]
                if (original.dtype != saved.dtype or original.shape != saved.shape
                        or original.tobytes() != saved.tobytes()):
                    raise ValueError(f"Frozen copy differs in {key}")

    if path.exists():
        verify_copy(path)
    else:
        staged = path.with_name("frozen.reuse.npz")
        atomic_npz(staged, identity=identity, **arrays)
        try:
            verify_copy(staged)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    return {"source": str(source), "source_sha256": source_sha, "source_identity": source_identity,
            "new_identity": identity, "copy_sha256": file_sha256(path)}


def diagnose_gradients(model, tokens, data, candidates, config, device):
    query = data.train[0]
    for index, (name, branches) in enumerate((
        ("ranking", ("encoder", "projection")), ("query_ce", ("encoder", "query_category")),
        ("doc_ce", ("encoder", "doc_category")),
    )):
        model.zero_grad(set_to_none=True)
        # Verify the gradient path in FP32 even when subsequent updates use autocast.
        terms = train_losses(model, tokens, query, candidates, data.labels[query], config, device, torch.float32)
        if not torch.isfinite(terms).all():
            raise FloatingPointError("Non-finite smoke loss")
        terms[index].backward()
        norms = {branch: gradient_norm(model, branch) for branch in branches}
        if any(not math.isfinite(value) or value <= 0 for value in norms.values()):
            raise FloatingPointError(f"Missing or non-finite gradient for {name}: {norms}")
        log("smoke_gradient", loss=name, norms=norms)
    model.zero_grad(set_to_none=True)


def profile_max_lengths(model, tokens, config, label, device, dtype, scaler, *, group_size=8):
    tokenizer = model.encoder.tokenizer
    def sequence(width):
        return ([tokenizer.cls_token_id] + [tokenizer.unk_token_id] * (width - 2) + [tokenizer.sep_token_id],
                [1] + [0] * (width - 2) + [1])

    torch.cuda.reset_peak_memory_stats(device)
    reviews = [sequence(config["query_length"])] * 5
    products = [sequence(config["doc_length"])] * group_size
    losses = losses_for_rows(model, tokens, reviews, products, label, config, device, dtype)
    if not torch.isfinite(losses).all():
        raise FloatingPointError("Non-finite maximum-length smoke losses")
    scaler.scale(losses.sum()).backward()
    model.zero_grad(set_to_none=True)
    log("smoke_max_length", query_length=config["query_length"], doc_length=config["doc_length"], products=group_size,
        **peak_memory(device))


def train_epoch(model, tokens, data, config, device, dtype, epoch, stage, pools, optimizer, scheduler,
                scaler, state, save, effective_batch, *, sampler=None, end_cursor=None):
    model.train()
    train = config["training"]
    order = np.random.default_rng([config.get("training_seed", config["seed"]), epoch]).permutation(len(data.train))
    end = len(order) if end_cursor is None else end_cursor
    if not state["cursor"] <= end <= len(order) or (end != len(order) and end % effective_batch):
        raise ValueError("Training interval must end at an optimizer batch boundary")
    weights = torch.tensor([1., config["category"]["query_weight"], config["category"]["doc_weight"]],
                           device=device, dtype=torch.float32)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for start in range(state["cursor"], end, effective_batch):
        block = order[start:min(start + effective_batch, end)]
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(3, device=device)
        fallbacks = 0
        for row in block:
            if sampler is None:
                candidates, fallback = sample_candidates(data, row, epoch, stage, config, *pools)
            else:
                candidates, fallback = sampler(row, epoch)
            query = data.train[row]
            terms = train_losses(model, tokens, query, candidates, data.labels[query], config, device, dtype)
            loss = (terms * weights).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, train row {row}")
            scaler.scale(loss / len(block)).backward()
            totals += terms.detach()
            fallbacks += fallback
        previous_scale = scaler.get_scale()
        if not scaler.is_enabled():
            grad_norm = gradient_norm(model, "")
            if not math.isfinite(grad_norm):
                raise FloatingPointError("Non-finite training gradient")
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < previous_scale
        if not skipped:
            scheduler.step()
            state["updates"] += 1
        state["cursor"] = start + len(block)
        step = start // effective_batch + 1
        if step == 1 or step % train["log_every"] == 0 or state["cursor"] == end or skipped:
            ranking, q_ce, d_ce = (totals / len(block)).tolist()
            log("train", epoch=epoch, seen=state["cursor"], total=len(order), updates=state["updates"],
                ranking=ranking, query_ce=q_ce, doc_ce=d_ce, skipped=skipped, fallbacks=fallbacks,
                lr=scheduler.get_last_lr(), seconds=round(time.perf_counter() - started, 1), **peak_memory(device))
        if step % train["checkpoint_every"] == 0 or state["cursor"] == end:
            save()
    optimizer.zero_grad(set_to_none=True)


def run(config, args, data, device, dtype, catalog_device):
    train = config["training"]
    stop = train["until_epoch"] if args.until_epoch is None else args.until_epoch
    if not 1 <= stop <= train["max_epochs"]:
        raise ValueError("--until-epoch must fall within the configured schedule")
    epochs = [1, 3, 5] if args.smoke else list(range(1, train["max_epochs"] + 1))
    eval_epochs = set(epochs if args.smoke else config["evaluation"]["epochs"])
    effective_batch = min(2, len(data.train)) if args.smoke else train["effective_batch"]
    output = run_directory(args.run_id)
    execution_path = output / "execution.json"
    frozen_source = resolve(args.frozen_from).resolve() if args.frozen_from is not None else None
    if frozen_source is not None:
        if frozen_source == output.resolve():
            raise ValueError("--frozen-from must reference a different run")
        check_frozen_source(frozen_source, config, data.identity)
    last_path = output / "last.pt"
    identity = fingerprint({"config": config, "inputs": data.identity, "smoke": args.smoke, "dtype": str(dtype),
                            "device": str(device), "torch": torch.__version__})
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"Missing resumable checkpoint: {last_path}")
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint configuration, precision or inputs differ")
    else:
        if output.exists():
            raise FileExistsError(f"Run already exists: {output}. Use --resume or a new run ID.")
        checkpoint = None

    encoder = frozen_encoder(config, device)
    tokens = Tokens(encoder.tokenizer, data, config)
    log("tokenized", fallback_reviews=tokens.fallback_reviews, fallback_products=tokens.fallback_products)
    model = Retriever(encoder, data.taxonomy, config).to(device)
    lora = [p for p in model.encoder.parameters() if p.requires_grad]
    heads = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([{"params": lora, "lr": train["lora_lr"]},
                                   {"params": heads, "lr": train["head_lr"]}],
                                  weight_decay=train["weight_decay"])
    scheduler = scheduler_for(optimizer, len(epochs) * math.ceil(len(data.train) / effective_batch),
                              train["warmup_fraction"])
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    state = {"epoch_index": 0, "cursor": 0, "updates": 0, "history": {}, "best_epoch": None}
    if checkpoint is not None:
        model.restore_trainable(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_rng(checkpoint["rng"])
        state = checkpoint["state"]
        del checkpoint

    def save():
        atomic_checkpoint(last_path, {"identity": identity, "state": state, "model": model.trainable_state(),
                                      "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                      "scaler": scaler.state_dict(), "rng": capture_rng()})

    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "config.json", config)
        write_json(output / "splits.json", data.split)
        write_json(output / "catalog_ids.json", data.catalog_ids)
        write_json(output / "validation_query_ids.json", [data.query_ids[i] for i in data.valid])
        write_json(output / "inputs.json", data.identity)
        save()
    # Reuse the initialized base before updating the adapters. An interrupted run
    # can only have trained after the frozen pool was committed to disk.
    model.eval()
    frozen_path = output / "frozen.npz"
    if (state["epoch_index"] or state["cursor"]) and not frozen_path.is_file():
        raise FileNotFoundError("Restore frozen.npz from the run before resuming training")
    if frozen_source is not None:
        receipt = reuse_frozen(frozen_source, frozen_path, config, data, identity)
        execution = read_json(execution_path) if execution_path.exists() else {}
        recorded = execution.get("frozen_from")
        if recorded is not None and recorded != receipt:
            raise ValueError("Frozen source differs from the recorded execution")
        execution["frozen_from"] = receipt
        staged = execution_path.with_suffix(".tmp.json")
        write_json(staged, execution)
        staged.replace(execution_path)
        log("frozen_reused", **receipt)
    dense, baseline = frozen_results(encoder, tokens, data, config, device, frozen_path, identity,
                                     sync_batches=args.sync_frozen_batches)
    log("frozen_baseline", **baseline)
    if args.smoke and state["epoch_index"] == state["cursor"] == 0:
        model.train()
        candidates, _ = sample_candidates(data, 0, 1, config["curriculum"][0], config)
        diagnose_gradients(model, tokens, data, candidates, config, device)
        if device.type == "cuda":
            profile_max_lengths(model, tokens, config, data.labels[data.train[0]], device, dtype, scaler)
        save()

    global_pool = same_pool = None
    selected_k = config["evaluation"]["select_k"]
    for index in range(state["epoch_index"], len(epochs)):
        epoch = epochs[index]
        if (not args.smoke or args.until_epoch is not None) and epoch > stop:
            break
        stage = next(s for s in config["curriculum"] if epoch <= s["through_epoch"])
        if stage["same"] and global_pool is None:
            source_epoch = epochs[index - 1] if args.smoke else config["curriculum"][1]["through_epoch"]
            source = output / f"epoch_{source_epoch:02d}.pt"
            pool_identity = fingerprint([identity, file_sha256(source)])
            pool_path = output / "maxsim_pool.npz"
            if not pool_path.exists() and (epoch != source_epoch + (2 if args.smoke else 1) or state["cursor"]):
                raise FileNotFoundError("Restore maxsim_pool.npz from the run before resuming past mining")
            global_pool, same_pool = mine(model, tokens, data, config, device, dtype, catalog_device, dense,
                                          pool_path, pool_identity, log)
        train_epoch(model, tokens, data, config, device, dtype, epoch, stage, (dense, global_pool, same_pool),
                    optimizer, scheduler, scaler, state, save, effective_batch)
        if epoch in eval_epochs or epoch == stop:
            weights_path = output / f"epoch_{epoch:02d}.pt"
            if not weights_path.exists():
                atomic_checkpoint(weights_path, {"identity": identity, "epoch": epoch, "model": model.trainable_state()})
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            result = evaluate(model, tokens, data, config, device, dtype, catalog_device,
                              output / f"validation_{epoch:02d}.npz", file_sha256(weights_path), log)
            state["history"][str(epoch)] = result
            best = state["best_epoch"]
            def key(row):
                return row[f"recall@{selected_k}"], row["recall@10"]
            if best is None or key(result) > key(state["history"][str(best)]):
                atomic_checkpoint(output / "best.pt", {"identity": identity, "epoch": epoch,
                                                        "model": model.trainable_state(), "metrics": result})
                state["best_epoch"] = epoch
            log("evaluation", epoch=epoch, best_epoch=state["best_epoch"], **result, **peak_memory(device))
        state["epoch_index"] = index + 1
        state["cursor"] = 0
        save()
    summary = {"completed_epochs": epochs[:state["epoch_index"]], "best_epoch": state["best_epoch"],
               "selection_metric": f"recall@{selected_k}", "validation": state["history"],
               "frozen": baseline, "updates": state["updates"], "precision": str(dtype), "smoke": args.smoke}
    if config["category"]["query_weight"] == config["category"]["doc_weight"] == 0:
        summary["category_loss"] = "query_ce and doc_ce are computed and logged with zero gradient contribution"
    write_json(output / "summary.json", summary)
    log("complete", output=str(output), best_epoch=state["best_epoch"], updates=state["updates"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/contriever_maxsim_server.json", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--catalog-device", choices=("cpu", "gpu"))
    parser.add_argument("--until-epoch", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--frozen-from", type=Path, metavar="RUN_DIR",
                        help="Reuse the frozen pool from a run with matching frozen inputs")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--sync-frozen-batches", action="store_true",
                        help="Synchronize and trace each frozen product and review encode batch")
    parser.add_argument("--probe-frozen-products", type=int, nargs=2, metavar=("START", "STOP"),
                        help="Trace sorted product batches in the zero-based half-open range [START, STOP)")
    parser.add_argument("--probe-replay-prefix", action="store_true",
                        help="Replay earlier product batches before tracing the requested range")
    args = parser.parse_args()
    probe = args.probe_frozen_products
    if args.probe_replay_prefix and probe is None:
        parser.error("--probe-replay-prefix requires --probe-frozen-products")
    if args.frozen_from is not None and (probe is not None or args.check_data):
        parser.error("--frozen-from requires a training run")
    if probe is not None and (args.run_id or args.resume or args.smoke or args.check_data or args.until_epoch is not None):
        parser.error("The frozen product probe uses full data and runs independently of training")
    if not args.check_data and probe is None and not args.run_id:
        parser.error("--run-id is required for training")
    config = read_json(resolve(args.config))
    validate_config(config)
    data = ExperimentData(config, args.smoke and not args.check_data)
    log("data", train=len(data.train), validation=len(data.valid), catalog=len(data.catalog),
        paths=data.taxonomy.sizes[-1], **data.identity)
    if probe is not None:
        start, stop = probe
        batch_size = config["evaluation"]["encode_batch"]
        if (not 0 <= start < stop <= len(data.catalog) or start % batch_size
                or (stop % batch_size and stop != len(data.catalog))):
            parser.error("Probe bounds must be valid catalog batch boundaries (or the end of the catalog for STOP)")
    if args.check_data:
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the current Python environment")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed_runtime(config["seed"], config["training"]["cpu_threads"])
    dtype = runtime_dtype(device, config["training"]["precision"])
    catalog_device = args.catalog_device or config["evaluation"]["catalog_device"]
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        log("gpu", name=torch.cuda.get_device_name(device), free_mib=free // 2**20,
            total_mib=total // 2**20, precision=str(dtype), catalog_device=catalog_device)
    if probe is not None:
        encoder = frozen_encoder(config, device)
        tokens = Tokens(encoder.tokenizer, data, config)
        model = Retriever(encoder, data.taxonomy, config).to(device).eval()
        log("frozen_probe_start", start=start, stop=stop, batch_size=batch_size,
            replay_prefix=args.probe_replay_prefix)
        faulthandler.dump_traceback_later(30, repeat=True)
        try:
            encode_pooled(model.encoder, tokens, tokens.products, batch_size, device, kind="products", log=log,
                          probe_range=probe, replay_prefix=args.probe_replay_prefix)
        finally:
            faulthandler.cancel_dump_traceback_later()
        log("frozen_probe_complete", start=start, stop=stop)
        return
    run(config, args, data, device, dtype, catalog_device)
