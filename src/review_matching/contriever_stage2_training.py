"""Warm-start a Contriever MaxSim round with full-catalog hybrid negative mining."""

import argparse
import hashlib
import io
import json
import math
from functools import partial
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
import torch

from .category_hierarchy import capture_rng, restore_rng, scheduler_for, seed_runtime
from .contriever_maxsim_data import ExperimentData, Tokens, fingerprint
from .contriever_maxsim_model import Retriever, frozen_encoder
from .contriever_maxsim_training import diagnose_gradients, log, peak_memory, profile_max_lengths, runtime_dtype, train_epoch
from .contriever_stage2_mining import QUOTAS, bm25_candidates, sample_stage2, search_stage2, validation_metrics
from .dense_experiment import read_json, resolve, write_json
from .encoder_data import file_sha256
from .lora_training import run_directory
from .ltr_training import atomic_checkpoint
from .maxsim_experiment import atomic_npz


def merged_config(path):
    overrides = read_json(path)
    base = overrides.pop("base_config", None)
    if base is None:
        return overrides
    config = merged_config(resolve(base))
    for section in ("category", "training", "evaluation"):
        config[section].update(overrides.pop(section, {}))
    config.update(overrides)
    return config


def load_config(path):
    config = merged_config(path)
    options = config["stage2"]
    evaluation = config["evaluation"]
    training = config["training"]
    if options["negative_count"] not in QUOTAS:
        raise ValueError("Stage 2 supports 31, 23 or 15 negatives per query")
    if not (0 < options["dense_hard_cutoff"] < options["hard_depth"] < options["boundary_rank"]
            < options["source_depth"] <= evaluation["save_k"]
            and 10 <= evaluation["select_k"] <= options["source_depth"]):
        raise ValueError("Invalid sampling or evaluation rank cutoffs")
    if (not 0 < options["bm25_weight"] < 1 or not math.isfinite(options["rrf_constant"])
            or options["rrf_constant"] <= 0 or options["same_path_depth"] <= 0):
        raise ValueError("Invalid rank fusion or category pool settings")
    if min(training["effective_batch"], training["encode_chunk"], training["epochs"],
           options["progress_every"], evaluation["encode_batch"], evaluation["query_batch"],
           evaluation["doc_tile"]) <= 0:
        raise ValueError("Batch sizes, epoch count and progress interval must be positive")
    mode = training.get("encoder_mode", "lora")
    if mode not in {"lora", "full"}:
        raise ValueError("Encoder mode must be lora or full")
    if mode == "full" and not (0 < training.get("backbone_lr", 0) < math.inf):
        raise ValueError("Full fine-tuning requires a positive backbone_lr")
    return config


def model_contract(config, inputs):
    fields = ("model_id", "revision", "product_fields", "query_length", "doc_length", "projection_dim", "lora")
    return {**{key: config[key] for key in fields},
            "category": {key: config["category"][key] for key in ("head_hidden_dim", "head_dropout")},
            "inputs": {key: inputs[key] for key in ("catalog_sha256", "queries_sha256", "split_sha256")}}


def initial_weights(path, expected_contract, expected_sha256=None):
    """Read the epoch-5 archive or a prior round's weight-only checkpoint."""
    archived = tarfile.is_tarfile(path) if path.suffix != ".pt" else False
    if archived:
        members = {}
        parents = set()
        with tarfile.open(path, "r|*") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if member.isfile() and name.name in {"best.pt", "config.json", "inputs.json"}:
                    if name.name in members:
                        raise ValueError("Warm-start archive contains multiple run records")
                    members[name.name] = archive.extractfile(member).read()
                    parents.add(name.parent)
        if set(members) != {"best.pt", "config.json", "inputs.json"} or len(parents) != 1:
            raise ValueError("Expected best.pt, config.json and inputs.json from the same archived run")
        raw = members["best.pt"]
        source_contract = model_contract(json.loads(members["config.json"]), json.loads(members["inputs.json"]))
    else:
        raw = path.read_bytes()
        source_contract = None
    sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError("Warm-start checkpoint SHA-256 differs from the pinned weight file")
    checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    contract = checkpoint.get("contract", source_contract)
    if contract is None:
        contract = model_contract(read_json(path.parent / "config.json"), read_json(path.parent / "inputs.json"))
    if contract != expected_contract:
        raise ValueError("Warm-start model, inputs or split differs")
    weights = checkpoint["model"]
    if not weights or any(not torch.isfinite(value).all() for value in weights.values()):
        raise ValueError("Warm-start checkpoint has missing or non-finite weights")
    receipt = {"path": str(path), "member": "best.pt" if archived else None, "sha256": sha256,
               "epoch": checkpoint.get("epoch")}
    if checkpoint.get("encoder_mode") == "full":
        receipt["encoder_mode"] = "full"
    return weights, receipt


def interval_plan(queries, effective_batch, epochs, *, max_updates=None, extra_eval_updates=()):
    steps = math.ceil(queries / effective_batch)
    limit = epochs * steps if max_updates is None else max_updates
    if type(limit) is not int or not 0 < limit <= epochs * steps:
        raise ValueError("max_updates must fit within the configured training epochs")
    if any(type(update) is not int or not 0 < update <= limit for update in extra_eval_updates):
        raise ValueError("extra_eval_updates must be within the training schedule")
    checkpoints = set(extra_eval_updates) | {limit}
    checkpoints.update(range(steps, limit + 1, steps))
    if steps // 2:
        checkpoints.update(range(steps // 2, limit + 1, steps))
    plan = []
    for update in sorted(checkpoints):
        epoch, batch = divmod(update - 1, steps)
        plan.append((epoch + 1, min((batch + 1) * effective_batch, queries)))
    return plan


def reuse_mining_pool(source, destination, identity, bm25_identity, config, data, receipt):
    source_config = read_json(source / "config.json")
    source_inputs = read_json(source / "inputs.json")
    sampling = {key: value for key, value in config["stage2"].items()
                if key not in {"bm25_cache_dir", "progress_every"}}
    if (any(source_inputs.get(key) != value for key, value in data.identity.items())
            or source_inputs["warm_start"]["sha256"] != receipt["sha256"]
            or read_json(source / "catalog_ids.json") != data.catalog_ids
            or source_config["training_seed"] != config["training_seed"]
            or source_config["training"]["effective_batch"] != config["training"]["effective_batch"]
            or any(source_config["stage2"].get(key) != value for key, value in sampling.items())):
        raise ValueError("Source mining inputs, warm-start weights or sampling configuration differs")
    initial = torch.load(source / "weights_initial.pt", map_location="cpu", weights_only=True)
    if initial["contract"] != model_contract(config, data.identity):
        raise ValueError("Source mining model contract differs")
    # The legacy pool key contains its own run identity, including the old optimizer settings.
    source_identity = fingerprint([initial["identity"], bm25_identity, "mining"])
    depth = min(config["stage2"]["source_depth"], len(data.catalog))
    widths = {"top_rows": depth, "hybrid_rows": min(2 * depth, len(data.catalog)),
              "same_rows": max(map(len, data.same_path))}
    with np.load(source / "mining.npz", allow_pickle=False) as saved:
        if (saved["identity"].item() != source_identity or saved["done"].item() != len(data.train)
                or not np.array_equal(saved["query_rows"], data.train)):
            raise ValueError("Source mining pool is incomplete or its BM25/query provenance differs")
        pools = {key: saved[key] for key in widths}
    for key, array in pools.items():
        if (array.shape != (len(data.train), widths[key]) or array.dtype != np.int32
                or np.any((array < -1) | (array >= len(data.catalog)))):
            raise ValueError(f"Invalid source mining pool array: {key}")
    atomic_npz(destination, identity=identity, query_rows=data.train, done=len(data.train), **pools)
    log("mining_reused", source=str(source), queries=len(data.train), source_identity=source_identity)


def run(config, args, data, device, dtype, catalog_device):
    output = run_directory(args.run_id)
    training = config["training"]
    options = config["stage2"]
    full_finetuning = training.get("encoder_mode") == "full"
    epochs = 1 if args.smoke else training["epochs"]
    effective_batch = min(2, len(data.train)) if args.smoke else training["effective_batch"]
    plan = interval_plan(len(data.train), effective_batch, epochs,
                         max_updates=None if args.smoke else training.get("max_updates"),
                         extra_eval_updates=() if args.smoke else training.get("extra_eval_updates", ()))
    end_epoch, end_cursor = plan[-1]
    total_steps = ((end_epoch - 1) * math.ceil(len(data.train) / effective_batch)
                   + math.ceil(end_cursor / effective_batch))
    last = output / "last.pt"
    contract = model_contract(config, data.identity)
    if args.resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        receipt = checkpoint["init"]
        weights = checkpoint["model"]
        mining_from = read_json(output / "inputs.json").get("mining_from")
    else:
        if output.exists():
            raise FileExistsError(f"Run already exists: {output}. Use --resume or a new run ID.")
        checkpoint = None
        weights, receipt = initial_weights(resolve(args.init or config["init"]), contract,
                                           None if args.init else config["init_member_sha256"])
        mining_from = str(resolve(args.mining_from)) if args.mining_from else None
    identity = fingerprint({"version": 1, "config": config, "data": data.identity,
                            "init_sha256": receipt["sha256"], "smoke": args.smoke,
                            "device": str(device), "dtype": str(dtype), "catalog_device": catalog_device,
                            "torch": torch.__version__})
    if checkpoint is not None and checkpoint["identity"] != identity:
        raise ValueError("Resume configuration, inputs or runtime differs")

    log("warm_start", **receipt)
    encoder = frozen_encoder(config, device)
    tokens = Tokens(encoder.tokenizer, data, config)
    saved_full = full_finetuning if args.resume else receipt.get("encoder_mode") == "full"
    if saved_full and not full_finetuning:
        raise ValueError("A full encoder checkpoint requires the full fine-tuning configuration")
    model = Retriever(encoder, data.taxonomy, config, full_finetuning=saved_full).to(device)
    model.restore_trainable(weights)
    del weights
    if full_finetuning and not saved_full:
        model.merge_lora_for_training()
    encoder_params = [param for param in model.encoder.parameters() if param.requires_grad]
    heads = [param for name, param in model.named_parameters() if param.requires_grad and not name.startswith("encoder.")]
    encoder_lr = training["backbone_lr" if full_finetuning else "lora_lr"]
    if full_finetuning:
        log("full_finetune", backbone_lr=encoder_lr, encoder_parameters=sum(p.numel() for p in encoder_params))
    optimizer = torch.optim.AdamW([{"params": encoder_params, "lr": encoder_lr},
                                   {"params": heads, "lr": training["head_lr"]}],
                                  weight_decay=training["weight_decay"])
    scheduler = scheduler_for(optimizer, total_steps, training["warmup_fraction"])
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    state = {"cursor": 0, "interval": 0, "updates": 0, "history": {}, "best": {}}
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_rng(checkpoint["rng"])
        state = checkpoint["state"]
        del checkpoint

    def save():
        atomic_checkpoint(last, {"identity": identity, "init": receipt, "state": state,
                                 "model": model.trainable_state(), "optimizer": optimizer.state_dict(),
                                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng()})

    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "config.json", config)
        inputs = {**data.identity, "warm_start": receipt}
        if mining_from:
            inputs["mining_from"] = mining_from
        write_json(output / "inputs.json", inputs)
        write_json(output / "splits.json", data.split)
        write_json(output / "catalog_ids.json", data.catalog_ids)
        write_json(output / "validation_query_ids.json", [data.query_ids[row] for row in data.valid])
        save()

    bm25_train, bm25_valid, bm25_identity = bm25_candidates(data, config, args.smoke, log)
    search = partial(search_stage2, model, tokens, data, config, device, dtype, catalog_device)
    selected_k = config["evaluation"]["select_k"]

    def assess(label, epoch, seen):
        weights_path = output / f"weights_{label}.pt"
        payload = {"identity": identity, "epoch": epoch, "queries_seen": seen,
                   "contract": contract, "model": model.trainable_state()}
        if full_finetuning:
            payload["encoder_mode"] = "full"
        if not weights_path.exists():
            atomic_checkpoint(weights_path, payload)
        cache_identity = fingerprint([identity, bm25_identity, file_sha256(weights_path)])
        evaluation_path = output / f"validation_{label}.npz"
        results = search(bm25_valid, evaluation_path, cache_identity, log)
        scores = validation_metrics(results, data, config)
        state["history"][label] = scores
        for name, filename in (("dense", "best.pt"), ("hybrid", "best_hybrid.pt")):
            previous = state["best"].get(name)
            candidate = scores[name]
            key = (candidate[f"recall@{selected_k}"], candidate["recall@10"])
            if previous is not None:
                incumbent = state["history"][previous][name]
                if key <= (incumbent[f"recall@{selected_k}"], incumbent["recall@10"]):
                    continue
            atomic_checkpoint(output / filename, {**payload, "metrics": candidate, "evaluation": evaluation_path.name})
            state["best"][name] = label
        log("evaluation", checkpoint=label, **scores, **peak_memory(device))

    pool_path = output / "mining.npz"
    if (state["interval"] or state["cursor"]) and not pool_path.is_file():
        raise FileNotFoundError("Restore mining.npz before resuming a started Stage 2 round")
    if (state["interval"] or state["cursor"]) and "initial" not in state["history"]:
        raise ValueError("Missing initial evaluation in the training checkpoint")
    pool_identity = fingerprint([identity, bm25_identity, "mining"])
    if mining_from and not pool_path.is_file():
        reuse_mining_pool(Path(mining_from), pool_path, pool_identity, bm25_identity, config, data, receipt)
    if "initial" not in state["history"]:
        assess("initial", 0, 0)
        save()
    if state["interval"] or state["cursor"]:
        with np.load(pool_path, allow_pickle=False) as archive:
            if archive["done"].item() != len(data.train):
                raise ValueError("A started Stage 2 round requires a completed mining pool")
    pools = search(bm25_train, pool_path, pool_identity, log, mining=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def sampler(row, epoch):
        return sample_stage2(data, row, epoch, config, pools["top_rows"][row], pools["hybrid_rows"][row],
                             pools["same_rows"][row], bm25_train[row])

    if args.smoke and state["interval"] == state["cursor"] == 0:
        rng = capture_rng()
        model.train()
        candidates, _ = sampler(0, 1)
        diagnose_gradients(model, tokens, data, candidates, config, device)
        if device.type == "cuda":
            profile_max_lengths(model, tokens, config, data.labels[data.train[0]], device, dtype, scaler,
                                group_size=options["negative_count"] + 1)
        restore_rng(rng)

    log("training_plan", epochs=epochs, updates=total_steps, negative_count=options["negative_count"], smoke=args.smoke)
    for i in range(state["interval"], len(plan)):
        epoch, end = plan[i]
        if state["cursor"] < end:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            train_epoch(model, tokens, data, config, device, dtype, epoch, None, None, optimizer,
                        scheduler, scaler, state, save, effective_batch, sampler=sampler, end_cursor=end)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        assess(f"epoch_{epoch:02d}_q{end:05d}", epoch, end)
        if end == len(data.train):
            state["cursor"] = 0
        state["interval"] = i + 1
        save()
    write_json(output / "summary.json", {"status": "complete", "smoke": args.smoke, "init": receipt, "epochs": epochs,
               "updates": state["updates"], "negative_count": options["negative_count"],
               **({"stop_at": {"epoch": end_epoch, "queries_seen": end_cursor}} if end_cursor < len(data.train) else {}),
               "selection_metric": f"recall@{selected_k}", "best": state["best"], "validation": state["history"]})
    log("complete", output=str(output), best=state["best"], updates=state["updates"], smoke=args.smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/contriever_maxsim_stage2.json")
    parser.add_argument("--run-id")
    parser.add_argument("--init", help="Warm-start archive or selected weight checkpoint from a previous round")
    parser.add_argument("--mining-from", help="Reuse the completed mining pool from this Stage 2 run directory")
    parser.add_argument("--negative-count", type=int, choices=QUOTAS)
    parser.add_argument("--epochs", type=int, help="Total training epochs for this round, including the LR schedule")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--catalog-device", choices=("cpu", "gpu"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    if args.resume and (args.init or args.check_data):
        parser.error("--resume reads last.pt; use --init for a new round")
    if args.mining_from and (args.resume or args.check_data):
        parser.error("--mining-from applies to a new training run; resume uses its saved pool")
    if args.epochs is not None and (args.epochs < 1 or args.smoke):
        parser.error("--epochs must be positive and applies to full runs")
    if not args.check_data and not args.run_id:
        parser.error("--run-id is required for training")
    config = load_config(resolve(args.config))
    if args.negative_count is not None:
        config["stage2"]["negative_count"] = args.negative_count
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    data = ExperimentData(config, args.smoke and not args.check_data)
    log("data", train=len(data.train), validation=len(data.valid), catalog=len(data.catalog),
        split_sha256=data.identity["split_sha256"])
    if args.check_data:
        _, receipt = initial_weights(resolve(args.init or config["init"]), model_contract(config, data.identity),
                                     None if args.init else config["init_member_sha256"])
        log("checked", **receipt)
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in the current Python environment")
        torch.cuda.set_device(device)
    seed_runtime(config["training_seed"], config["training"]["cpu_threads"])
    dtype = runtime_dtype(device, config["training"]["precision"])
    catalog_device = args.catalog_device or config["evaluation"]["catalog_device"]
    run(config, args, data, device, dtype, catalog_device)
