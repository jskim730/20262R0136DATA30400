"""Single-GPU E5 training, exact catalog validation and update-boundary resume."""

from dataclasses import replace
import gc
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from .dense import exact_gold_ranks, validate_vectors
from .data_contract import current_data_identity
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256, load_source
from .encoder_experiment import runtime_info
from .encoding import EncoderConfig, mean_reviews
from .lora_data import TrainingData, TokenStore
from .lora_model import load_model, retrieval_scores
from .ltr_data import digest_json
from .ltr_training import atomic_checkpoint, autocast, precision_settings, seed_runtime
from .paths import PROJECT_ROOT, project_path


def validate_config(config):
    t, c, m, e = (config[k] for k in ("training", "category", "mining", "evaluation"))
    positive = ("epochs", "microbatch_queries", "effective_batch_queries", "encode_chunk_size",
                "cpu_threads", "checkpoint_every_steps", "log_every_steps", "tokenize_batch_size", "pad_to_multiple_of")
    if any(type(t[k]) is not int or t[k] < 1 for k in positive):
        raise ValueError("Training counts must be positive integers")
    if t["effective_batch_queries"] % t["microbatch_queries"]:
        raise ValueError("Effective batch must be divisible by microbatch")
    if t["lora_learning_rate"] <= 0 or t["head_learning_rate"] <= 0 or t["weight_decay"] < 0:
        raise ValueError("Invalid learning rate/weight decay")
    if not 0 <= t["warmup_fraction"] < 1 or c["weight"] < 0:
        raise ValueError("Invalid warmup/category weight")
    if t["max_grad_norm"] is not None and t["max_grad_norm"] <= 0:
        raise ValueError("max_grad_norm must be null or positive")
    negatives = [m[k + "_negatives"] for k in ("dense", "bm25", "random")]
    if any(type(n) is not int or n < 0 for n in negatives) or sum(negatives) < 1:
        raise ValueError("At least one negative is required")
    if config["ranking"]["temperature"] <= 0 or config["ranking"]["aggregation"] not in {"mean", "max", "top2", "top3", "top4", "top5"}:
        raise ValueError("Invalid ranking objective")
    if any(type(e[k]) is not int or e[k] < 1 for k in ("encode_batch_size", "query_batch_size")):
        raise ValueError("Invalid evaluation batch")
    if 10 not in e["cutoffs"] or e["select_metric"] not in {f"recall@{k}" for k in e["cutoffs"]}:
        raise ValueError("Selection metric must be a configured retrieval recall")


def setup(config, data):
    validate_config(config)
    t = config["training"]
    seed_runtime(config["seed"], t["cpu_threads"])
    random.seed(config["seed"])
    device = torch.device(t["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select the SageMaker CUDA PyTorch kernel")
    dtype = precision_settings(device, t["precision"])
    enc = EncoderConfig.load(resolve(config["encoder_config"]))
    enc = replace(enc, device=str(device), dtype=str(dtype).split(".")[-1])
    if enc.pooling != "mean" or not enc.normalize or enc.query_mode != "per_review":
        raise ValueError("LoRA workflow requires normalized per-review mean-token E5")
    model = load_model(enc, config, data.tree, PROJECT_ROOT / "cache/huggingface")
    tokens = TokenStore(model.encoder.tokenizer, data, enc, t["tokenize_batch_size"])
    return model, tokens, dtype


def encode_records(model, tokens, records, dtype, chunk_size, multiple):
    device = next(model.parameters()).device
    parts = []
    for start in range(0, len(records), chunk_size):
        batch = tokens.pad(records[start:start + chunk_size], device, multiple)
        with autocast(device, dtype):
            parts.append(model.encoder(batch))
    return torch.cat(parts)


def batch_loss(model, tokens, data, queries, epoch, dtype):
    reviews, products, inverse, labels = tokens.training_batch(data, queries, epoch)
    t = model.config["training"]
    q = encode_records(model, tokens, reviews, dtype, t["encode_chunk_size"], t["pad_to_multiple_of"])
    p = encode_records(model, tokens, products, dtype, t["encode_chunk_size"], t["pad_to_multiple_of"])
    inverse = torch.as_tensor(inverse, device=q.device, dtype=torch.long)
    labels = torch.as_tensor(labels, device=q.device, dtype=torch.long)
    # [B*5,D] -> [B,5,D]; [U,D] -> [B,1+negatives,D], preserving autograd.
    return model.losses(q.reshape(len(queries), 5, -1), p[inverse], labels)


@torch.inference_mode()
def infer_records(model, tokens, records, dtype, batch_size, progress=None):
    model.eval()
    order = sorted(range(len(records)), key=lambda i: len(records[i]["input_ids"]))
    dim = model.encoder.backbone.config.hidden_size
    result = np.empty((len(records), dim), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        values = encode_records(model, tokens, [records[i] for i in indices], dtype, batch_size,
                                model.config["training"]["pad_to_multiple_of"])
        result[indices] = values.cpu().numpy()
        if progress and (start // batch_size) % 200 == 0:
            print(json.dumps({"phase": progress, "encoded": start + len(indices), "total": len(order)}), flush=True)
    validate_vectors(result, result.shape)
    return result


def metrics(ranks, cutoffs):
    return {"queries": len(ranks), **{f"recall@{k}": float((ranks <= k).mean()) for k in cutoffs},
            "mrr@10": float(np.where(ranks <= 10, 1. / ranks, 0).mean())}


@torch.inference_mode()
def evaluate(model, tokens, data, queries, dtype, phase="validation"):
    """Full-catalog re-encoding; no gold injection or frozen-vector reuse."""
    started = time.perf_counter()
    e = model.config["evaluation"]
    products = infer_records(model, tokens, tokens.products, dtype, e["encode_batch_size"], phase + "_catalog")
    reviews = infer_records(model, tokens, [tokens.reviews[int(q) * 5 + j] for q in queries for j in range(5)],
                            dtype, e["encode_batch_size"], phase + "_reviews").reshape(len(queries), 5, -1)
    device = next(model.parameters()).device
    products = torch.from_numpy(products).to(device)
    ranks = []
    for start in range(0, len(queries), e["query_batch_size"]):
        qids = queries[start:start + e["query_batch_size"]]
        vectors = torch.from_numpy(reviews[start:start + len(qids)]).to(device)
        scores = retrieval_scores(vectors, products, model.config["ranking"]["aggregation"])
        ranks.extend(exact_gold_ranks(scores.cpu().numpy(), data.gold[qids]).tolist())
    ranks = np.asarray(ranks, dtype=np.int32)
    return {**metrics(ranks, e["cutoffs"]), "seconds": time.perf_counter() - started}, ranks


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def optimizer_for(model, config):
    t = config["training"]
    groups = []
    for head, lr in ((False, t["lora_learning_rate"]), (True, t["head_learning_rate"])):
        params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("category.") == head]
        if params:
            groups.append({"params": params, "lr": lr})
    return torch.optim.AdamW(groups, weight_decay=t["weight_decay"])


def scheduler_for(optimizer, total, fraction):
    warmup = int(total * fraction)
    def scale(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        return max(0., (total - step) / max(1, total - warmup))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def gradient_norm(model, prefix=None):
    grads = [p.grad.float().norm().square() for n, p in model.named_parameters()
             if p.requires_grad and p.grad is not None and (prefix is None or n.startswith(prefix))]
    if not grads:
        return 0.
    value = torch.stack(grads).sum().sqrt()
    if not torch.isfinite(value):
        raise FloatingPointError("Non-finite gradient; inspect loss and inputs before changing LR")
    return float(value)


def save_state(path, model, optimizer, scheduler, scaler, state):
    atomic_checkpoint(path, {**state, "model": model.trainable_state(), "optimizer": optimizer.state_dict(),
                             "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng()})


def restore_state(path, model, optimizer, scheduler, scaler, identity):
    # Only open checkpoints created locally by this workflow, never untrusted .pt files.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["identity"] != identity:
        raise ValueError("Resume configuration/data/code identity changed; create a new run")
    model.load_trainable_state(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"])
    return {k: v for k, v in state.items() if k not in {"model", "optimizer", "scheduler", "scaler", "rng"}}


def run_directory(run_id):
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("Use a simple unique run ID")
    return project_path("runs_dir") / run_id


def write_artifact_manifest(output):
    write_json(output / "artifacts.json", {"artifact_sha256": {
        p.relative_to(output).as_posix(): file_sha256(p) for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "artifacts.json" and not p.name.endswith(".tmp")}})


def read_category_head_init(directory, config, data):
    """Read the CPU pretraining artifact and verify it matches this fold and head."""
    if not config["category"]["enabled"]:
        raise ValueError("Category head initialization requires category.enabled=true")
    folder = resolve(directory)
    summary_path, weights_path = folder / "summary.json", folder / "category_head.pt"
    if not summary_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Upload summary.json and category_head.pt to {folder}")
    summary = read_json(summary_path)
    if summary["status"] != "complete" or summary["best_epoch"] < 1:
        raise ValueError("Category head pretraining must be complete")
    if summary["prepared_identity"] != data.identity or summary["split"] != config["split"]:
        raise ValueError("Category head was pretrained on a different prepared split")
    head_keys = ("hidden_dim", "dropout", "level_weights")
    if (any(summary["category_settings"][key] != config["category"][key] for key in head_keys)
            or summary["category_classes"] != [len(level) for level in data.tree.levels]
            or summary["category_head_code_sha256"] != file_sha256(PROJECT_ROOT / "src/review_matching/lora_model.py")):
        raise ValueError("Pretrained category head structure differs from the joint model")
    encoder = read_json(resolve(config["encoder_config"]))
    if any(summary["frozen_encoder"][key] != encoder[key] for key in ("model_id", "revision")):
        raise ValueError("Category head was pretrained with a different frozen encoder")
    weight_hash = summary["artifact_sha256"][weights_path.name]
    check_hashes(folder, {weights_path.name: weight_hash})
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    return weights, {"run_id": summary["run_id"], "epoch": summary["best_epoch"],
                     "validation_loss": summary["best_validation"]["loss"],
                     "checkpoint_sha256": weight_hash, "summary_sha256": file_sha256(summary_path)}


def training_identity(config, data, smoke, category_head_init=None):
    files = [*sorted((PROJECT_ROOT / "src/review_matching").glob("*.py")), resolve(config["encoder_config"])]
    inputs = {"config": config, "data": data.identity, "smoke": smoke,
              "code": {p.name: file_sha256(p) for p in files}}
    if category_head_init is not None:
        inputs["category_head_init"] = category_head_init
    return digest_json(inputs)


def reuse_frozen_validation(run_id, config, data, valid, smoke, encoder_settings):
    source = run_directory(run_id)
    meta = read_json(source / "run.json")
    old_config = read_json(source / "config.json")
    if (meta["smoke"] != smoke or meta["prepared_identity"] != data.identity
            or meta["valid_queries"] != len(valid)
            or read_json(source / "splits.json")["valid"][:len(valid)] != valid.tolist()):
        raise ValueError("Frozen reference needs the same prepared data and validation queries (smoke/full)")
    if digest_json(read_json(source / "encoder_config.json")) != digest_json(encoder_settings):
        raise ValueError("Frozen reference encoder settings differ")
    if (any(old_config[k] != config[k] for k in ("seed", "lora"))
            or old_config["ranking"]["aggregation"] != config["ranking"]["aggregation"]
            or old_config["training"]["pad_to_multiple_of"] != config["training"]["pad_to_multiple_of"]
            or any(old_config["evaluation"][k] != config["evaluation"][k]
                   for k in ("encode_batch_size", "query_batch_size"))):
        raise ValueError("Frozen reference scoring or encoding settings differ")

    path = source / "frozen_valid_ranks.npy"
    ranks = np.load(path, allow_pickle=False)
    if (ranks.shape != (len(valid),) or not np.issubdtype(ranks.dtype, np.integer)
            or np.any(ranks < 1) or np.any(ranks > len(data.catalog))):
        raise ValueError("Invalid frozen reference ranks")
    previous = read_json(source / "frozen_valid.json")
    original_metrics = metrics(ranks, old_config["evaluation"]["cutoffs"])
    if any(key not in previous or not math.isclose(value, previous[key])
           for key, value in original_metrics.items()):
        raise ValueError("Frozen reference ranks and metrics disagree")
    baseline = metrics(ranks, config["evaluation"]["cutoffs"])
    return {**baseline, "seconds": 0.0, "reused_from": run_id,
            "reference_ranks_sha256": file_sha256(path)}, ranks


def run_training(config, run_id, smoke=True, resume=False, category_head_init_dir=None):
    validate_config(config)
    output = run_directory(run_id)
    if resume and category_head_init_dir is not None:
        raise ValueError("Resume restores the category head from last.pt; omit category_head_init_dir")
    if resume:
        if not (output / "last.pt").is_file():
            raise FileNotFoundError("Resume needs last.pt; use a new run ID for a fresh run")
    elif output.exists():
        raise FileExistsError(f"Run already exists: {output}; choose a new run ID or resume")
    data = TrainingData(config)
    weights, head_init = None, None
    previous = read_json(output / "run.json") if resume else None
    if previous is not None:
        head_init = previous.get("category_head_init")
    elif category_head_init_dir is not None:
        weights, head_init = read_category_head_init(category_head_init_dir, config, data)
    identity = training_identity(config, data, smoke, head_init)
    if previous is not None and previous["identity"] != identity:
        raise ValueError("Resume configuration/data/code changed")
    train = np.asarray(data.splits["train"])
    valid = np.asarray(data.splits["valid"])
    epochs = config["smoke"]["epochs"] if smoke else config["training"]["epochs"]
    if smoke:
        train, valid = train[:config["smoke"]["train_queries"]], valid[:config["smoke"]["valid_queries"]]
    model, tokens, dtype = setup(config, data)
    if weights is not None:
        model.category.load_state_dict(weights, strict=True)
        print(json.dumps({"phase": "category_head_initialized", **head_init}), flush=True)
    t = config["training"]
    effective, micro = t["effective_batch_queries"], t["microbatch_queries"]
    optimizer = optimizer_for(model, config)
    scheduler = scheduler_for(optimizer, math.ceil(len(train) / effective) * epochs, t["warmup_fraction"])
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    if not resume:
        reference_id = config["evaluation"].get("frozen_baseline_run_id")
        encoder_settings = model.encoder.settings.to_dict()
        if reference_id is not None:
            baseline, ranks = reuse_frozen_validation(reference_id, config, data, valid, smoke, encoder_settings)
            print(json.dumps({"phase": "frozen_valid_reused", "source_run_id": reference_id,
                              "queries": len(valid)}), flush=True)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "config.json", config)
        write_json(output / "encoder_config.json", encoder_settings)
        write_json(output / "taxonomy.json", data.tree.description())
        write_json(output / "runtime.json", runtime_info())
        write_json(output / "splits.json", data.splits)
        code = output / "code/src/review_matching"
        code.mkdir(parents=True)
        for path in (PROJECT_ROOT / "src/review_matching").glob("*.py"):
            shutil.copy2(path, code / path.name)
        for path in (PROJECT_ROOT / "scripts/lora.py", PROJECT_ROOT / "notebooks/06_e5_large_lora.ipynb"):
            target = output / "code" / path.relative_to(PROJECT_ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        if reference_id is None:
            baseline, ranks = evaluate(model, tokens, data, valid, dtype, "frozen_valid")
        np.save(output / "frozen_valid_ranks.npy", ranks)
        write_json(output / "frozen_valid.json", baseline)
        state = {"identity": identity, "epoch": 0, "next_position": 0, "step": 0,
                 "best_epoch": 0, "best_metrics": baseline, "history": []}
        write_json(output / "run.json", {"identity": identity, "smoke": smoke, "status": "training",
                   "category_head_init": head_init,
                   "prepared_identity": data.identity, "train_queries": len(train), "valid_queries": len(valid),
                   "lora_parameters": sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")),
                   "head_parameters": sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("category."))})
        atomic_checkpoint(output / "best.pt", {"model": model.trainable_state(), "metrics": baseline, "epoch": 0})
        save_state(output / "last.pt", model, optimizer, scheduler, scaler, state)
    else:
        state = restore_state(output / "last.pt", model, optimizer, scheduler, scaler, identity)
        # Discard log entries for work replayed after the latest durable update.
        log_path = output / "train.jsonl"
        if log_path.exists():
            records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
            log_path.write_text("".join(json.dumps(r) + "\n" for r in records if r["step"] <= state["step"]), encoding="utf-8")
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(state["epoch"], epochs):
        order = np.random.default_rng(config["seed"] + epoch).permutation(train)
        epoch_started = time.perf_counter()
        for start in range(state["next_position"], len(order), effective):
            model.train()
            group = order[start:start + effective]
            optimizer.zero_grad(set_to_none=True)
            sums = np.zeros(7, dtype=np.float64)
            step_started = time.perf_counter()
            for offset in range(0, len(group), micro):
                selected = group[offset:offset + micro]
                loss, ranking, category, levels = batch_loss(model, tokens, data, selected, epoch, dtype)
                weight = len(selected) / len(group)  # handles last partial update exactly
                scaler.scale(loss * weight).backward()
                sums += weight * np.asarray([float(loss.detach()), float(ranking.detach()), float(category.detach()),
                                             *levels.detach().cpu().tolist()])
            scaler.unscale_(optimizer)
            norm = gradient_norm(model)
            encoder_norm = gradient_norm(model, "encoder.")
            if state["step"] == 0 and encoder_norm == 0:
                raise RuntimeError("No ranking/auxiliary gradient reached LoRA")
            if t["max_grad_norm"] is not None:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], t["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            state.update(epoch=epoch, next_position=start + len(group), step=state["step"] + 1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            record = {"step": state["step"], "epoch": epoch + 1, "queries": len(group),
                      "loss": sums[0], "ranking_loss": sums[1], "category_loss": sums[2],
                      "category_per_level": sums[3:].tolist(), "gradient_norm": norm,
                      "lora_gradient_norm": encoder_norm, "seconds": time.perf_counter() - step_started,
                      "learning_rates": [g["lr"] for g in optimizer.param_groups]}
            if device.type == "cuda":
                record.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                              peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
            with (output / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            if state["step"] % t["log_every_steps"] == 0 or state["step"] == 1:
                print(json.dumps(record), flush=True)
            if state["step"] % t["checkpoint_every_steps"] == 0 or state["next_position"] == len(order):
                # Validation can take minutes. A restart here should only repeat validation.
                save_state(output / "last.pt", model, optimizer, scheduler, scaler, state)
        training_seconds = time.perf_counter() - epoch_started
        report, ranks = evaluate(model, tokens, data, valid, dtype, "valid")
        report.update(epoch=epoch + 1, training_seconds=training_seconds)
        np.save(output / f"valid_epoch_{epoch + 1}_ranks.npy", ranks)
        state["history"].append(report)
        key = config["evaluation"]["select_metric"]
        if (report[key], report["recall@10"]) > (state["best_metrics"][key], state["best_metrics"]["recall@10"]):
            state.update(best_epoch=epoch + 1, best_metrics=report)
            atomic_checkpoint(output / "best.pt", {"model": model.trainable_state(), "metrics": report, "epoch": epoch + 1})
        state.update(epoch=epoch + 1, next_position=0)
        save_state(output / "last.pt", model, optimizer, scheduler, scaler, state)
        write_json(output / "history.json", state["history"])
        print(json.dumps({"validation": report, "best_epoch": state["best_epoch"]}), flush=True)
    write_json(output / "history.json", state["history"])
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_trainable_state(best["model"])
    model.encoder.backbone.save_pretrained(output / "adapter", safe_serialization=True)
    model.encoder.tokenizer.save_pretrained(output / "adapter")
    if model.category is not None:
        atomic_checkpoint(output / "category_head.pt", model.category.state_dict())
    run = read_json(output / "run.json")
    run.update(status="complete", best_epoch=state["best_epoch"], best_metrics=state["best_metrics"],
               invocation_training_seconds=time.perf_counter() - started)
    write_json(output / "run.json", run)
    write_artifact_manifest(output)
    del model, optimizer, tokens
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return run


def load_run(run_id):
    output = run_directory(run_id)
    run, config = read_json(output / "run.json"), read_json(output / "config.json")
    if run["status"] != "complete":
        raise ValueError("Finish or resume training before evaluation/export")
    check_hashes(output, read_json(output / "artifacts.json")["artifact_sha256"])
    data = TrainingData(config)
    if run["prepared_identity"] != data.identity:
        raise ValueError("Run/prepared identity differs")
    if training_identity(config, data, run["smoke"], run.get("category_head_init")) != run["identity"]:
        raise ValueError("Training code/config changed; restore the saved code/config before evaluation")
    model, tokens, dtype = setup(config, data)
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_trainable_state(best["model"])
    return output, run, model, tokens, data, dtype


def evaluate_outer(run_id):
    saved = run_directory(run_id) / "outer_evaluation.json"
    if saved.exists():
        check_hashes(saved.parent, read_json(saved.parent / "artifacts.json")["artifact_sha256"])
        return read_json(saved)
    output, run, model, tokens, data, dtype = load_run(run_id)
    queries = np.asarray(data.splits["test"])
    if run["smoke"]:
        queries = queries[:model.config["smoke"]["test_queries"]]
    fitted, ranks = evaluate(model, tokens, data, queries, dtype, "outer_fitted")
    with model.encoder.backbone.disable_adapter():
        frozen, base_ranks = evaluate(model, tokens, data, queries, dtype, "outer_frozen")
    np.save(output / "outer_fitted_ranks.npy", ranks)
    np.save(output / "outer_frozen_ranks.npy", base_ranks)
    report = {"smoke": run["smoke"], "best_epoch": run["best_epoch"], "fitted": fitted, "frozen": frozen,
              "delta": {key: fitted[key] - frozen[key] for key in fitted if key.startswith("recall@")},
              "interpretation": "product-group outer fold; prior full-dev design exploration means this is not an untouched holdout"}
    write_json(output / "outer_evaluation.json", report)
    write_artifact_manifest(output)
    return report


def export_embeddings(run_id, export_id, include_test=True):
    """Independent encoder artifact folder. The category head is never used for retrieval."""
    output, run, model, tokens, data, dtype = load_run(run_id)
    if run["smoke"]:
        raise ValueError("Smoke-trained runs cannot export production embeddings")
    destination = run_directory(export_id)
    destination.mkdir(parents=True, exist_ok=False)
    rows_by_name = {"catalog": data.catalog, "train_gold": data.queries}
    records_by_name = {"catalog": tokens.products, "train_gold": tokens.reviews}
    hashes = dict(data.manifest["sources"])
    if include_test:
        rows, hashes["test_queries"] = load_source("test_queries")
        rows_by_name["test_queries"] = rows
        enc = model.encoder.settings
        records_by_name["test_queries"] = tokens.tokenize(
            [r["text"] for q in rows for r in q["reviews"]], enc.query_prefix, enc.max_length,
            model.config["training"]["tokenize_batch_size"])
    report = {"status": "running", "run_id": export_id, "config": model.encoder.settings.to_dict(),
              "resolved_model_revision": model.encoder.resolved_revision, "training_run": run_id,
              "adapter_best_sha256": file_sha256(output / "best.pt"), "datasets": {},
              "aggregation": model.config["ranking"]["aggregation"],
              "source_manifest_sha256": file_sha256(PROJECT_ROOT / "data/source_manifest.json"),
              "input_data": current_data_identity(verify_files=True)}
    write_json(destination / "config.json", model.encoder.settings.to_dict())
    write_json(destination / "summary.json", report)
    for name, records in records_by_name.items():
        vectors = infer_records(model, tokens, records, dtype, model.config["evaluation"]["encode_batch_size"], name)
        rows = rows_by_name[name]
        folder = destination / name
        folder.mkdir()
        if name == "catalog":
            np.save(folder / "products.npy", vectors)
        else:
            reviews = vectors.reshape(len(rows), 5, -1)
            np.save(folder / "reviews.npy", reviews)
            np.save(folder / "queries.npy", mean_reviews(torch.from_numpy(reviews)).numpy())
        write_json(folder / "ids.json", [r["item_id" if name == "catalog" else "query_id"] for r in rows])
        report["datasets"][name] = {"encoded_rows": len(rows), "source_sha256": hashes[name]}
    report["status"] = "complete"
    write_json(destination / "summary.json", report)
    write_json(destination / "encoder_artifacts.json", {"status": "verified", "full": True, "run_id": export_id,
        "input_data": report["input_data"],
        "artifact_sha256": {p.relative_to(destination).as_posix(): file_sha256(p)
                            for p in sorted(destination.rglob("*")) if p.is_file()}})
    return report
