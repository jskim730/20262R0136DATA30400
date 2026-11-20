"""Continuous query SSL initialized from an audited existing best checkpoint.

The original round-based experiment remains unchanged. Student AdamW, plateau
scheduler, scaler, RNG and epoch position survive teacher refresh and resume.
"""

from copy import deepcopy
from itertools import count
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from . import category_hierarchy as cp
from . import query_category_ssl as qc


# Runtime hash from the original Colab patch used by existing checkpoints.
ORIGINAL_CONTINUOUS_SHA256 = "1368ad99559f20668b04dd6052e521faabc927d2bad860dce47a929b936a2498"
EXTENSION_CONTINUOUS_SHA256 = "a9fcf313a69bbc64074d5d49d2547bbd462cb60d20b24afcc75910eb57c2b203"


def validate_config(config):
    qc.validate_config(config)
    c = config["continuous"]
    for key in ("max_epochs", "early_stopping_patience", "teacher_refresh_epochs"):
        if key == "max_epochs" and c[key] is None:
            continue
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f"continuous.{key} must be a positive integer")
    if (not config["ssl"]["enabled"] or not math.isfinite(c["min_delta"]) or c["min_delta"] < 0
            or type(c["lr_patience"]) is not int or c["lr_patience"] < 0
            or not 0 < c["lr_factor"] < 1 or not 0 <= c["minimum_lr_multiplier"] <= 1):
        raise ValueError("Invalid continuous SSL stopping/scheduler settings")


def inspect_initial_run(data, config, initial_run):
    """Read metadata and check actual weights before any new run is created."""
    initial_run = Path(initial_run).resolve()
    run = cp.read_json(initial_run / "run.json")
    summary = cp.read_json(initial_run / "summary.json")
    if run["bundle_sha256"] != data.identity or run["identity"] != summary["identity"]:
        raise ValueError("Initial run uses a different input bundle or identity")
    if run["smoke"] or summary["smoke"] or summary["status"] != "complete":
        raise ValueError("Initialization requires a completed full-data run")
    for key in ("seed", "model", "split", "method", "loss"):
        if config[key] != run["config"][key]:
            raise ValueError(f"Initial classifier contract changed: {key}")
    if cp.read_json(initial_run / "splits.json") != {k: v.tolist() for k, v in data.split.items()}:
        raise ValueError("Initial split differs from the packaged 18k/2k split")
    taxonomy = cp.read_json(initial_run / "taxonomy.json")
    if taxonomy["paths"] != [list(p) for p in data.taxonomy.paths]:
        raise ValueError("Initial taxonomy order changed")
    checkpoint = (initial_run / summary["selected_checkpoint"]).resolve()
    if not checkpoint.is_relative_to(initial_run):
        raise ValueError("Unsafe selected checkpoint path")
    if cp.sha256(checkpoint) != summary["selected_checkpoint_sha256"]:
        raise ValueError("Initial best checkpoint hash mismatch")
    return {"initial_run": str(initial_run), "checkpoint": str(checkpoint),
            "checkpoint_sha256": summary["selected_checkpoint_sha256"],
            "run_json_sha256": cp.sha256(initial_run / "run.json"),
            "summary_json_sha256": cp.sha256(initial_run / "summary.json"),
            "selected_stage": summary["selected_stage"],
            "used_ssl": summary["selected_stage"] != "supervised",
            "reported_validation": summary["validation"]}


def scheduler_for(optimizer, settings):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=settings["lr_factor"], patience=settings["lr_patience"],
        threshold=settings["min_delta"], threshold_mode="abs",
        min_lr=[g["lr"] * settings["minimum_lr_multiplier"] for g in optimizer.param_groups])


def _pseudo(data, config, output, best, number, model, tokenizer, tokens, rows, device, dtype, code_hash=None):
    """Use one live GPU model; temporarily swap in best teacher weights.

    CPU snapshots preserve the current student without replacing Parameter
    objects, so AdamW moments remain attached to the student parameters.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"refresh_{number:04d}.npz"
    meta_path = target.with_suffix(".json")
    teacher_hash = cp.sha256(best)
    identity = cp.digest({"bundle": data.identity, "teacher": teacher_hash,
                          "rows": rows.tolist(), "threshold": config["ssl"]["confidence_threshold"],
                          "code": code_hash or cp.sha256(__file__), "device": str(device), "dtype": str(dtype)})
    if meta_path.exists():
        meta = cp.read_json(meta_path)
        if meta["identity"] != identity or cp.sha256(target) != meta["sha256"]:
            raise ValueError("Teacher cache changed")
    else:
        was_training, rng = model.training, cp.capture_rng()
        student = {k: v.detach().to(device="cpu", copy=True) for k, v in model.state_dict().items()}
        try:
            weights = torch.load(best, map_location="cpu", weights_only=True)
            model.load_state_dict(weights["model"], strict=True)
            del weights
            values = qc.score(model, tokenizer, tokens, rows, device, dtype,
                              config["training"]["evaluation_batch"])
        finally:
            model.load_state_dict(student, strict=True)
            model.train(was_training)
            cp.restore_rng(rng)
        del student
        confidence, guesses = values.max(1)
        keep = confidence.exp().numpy() >= config["ssl"]["confidence_threshold"]
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, rows=rows, log_probs=values.numpy())
        temporary.replace(target)
        meta = {"identity": identity, "file": target.name, "sha256": cp.sha256(target),
                "teacher_checkpoint_sha256": teacher_hash, "queries": len(rows),
                "accepted": int(keep.sum()), "coverage": float(keep.mean()),
                "confidence_threshold": config["ssl"]["confidence_threshold"],
                "accepted_per_leaf": np.bincount(guesses.numpy()[keep], minlength=data.taxonomy.sizes[-1]).tolist(),
                "scope": "Unverified predictions on unlabeled queries only."}
        cp.write_json(meta_path, meta)
    with np.load(target, allow_pickle=False) as values:
        np.testing.assert_array_equal(values["rows"], rows)
        teacher = torch.from_numpy(values["log_probs"].copy())
    if teacher.shape != (len(rows), data.taxonomy.sizes[-1]) or not torch.isfinite(teacher).all():
        raise ValueError("Invalid teacher probability tensor")
    torch.testing.assert_close(teacher.logsumexp(1), torch.zeros(len(rows)), rtol=0, atol=1e-5)
    return teacher, meta


def _epoch_totals():
    return {"supervised": 0., "pseudo": 0., "kl": 0., "queries": 0, "accepted": 0}


def _prune_best(output, selected):
    # Immutable epoch filenames keep last.pt valid if a new best save is interrupted.
    for path in (output / "checkpoints").glob("epoch_*.pt"):
        if path != output / selected:
            path.unlink()


def run_identity(data, config, source, device, dtype, smoke, code_hash=None):
    return cp.digest({"bundle": data.identity, "config": config, "initialization": source,
                      "smoke": smoke, "device": device.type, "dtype": str(dtype),
                      "versions": qc.runtime_versions(), "code": code_hash or cp.sha256(__file__),
                      "base_code": cp.sha256(qc.__file__), "head_code": cp.sha256(cp.__file__)})


def extend_early_stopped_run(data, original, output, device_name="cuda", overrides=None):
    """Fork an epoch-boundary checkpoint, optionally into a new runtime and schedule."""
    original, output = Path(original).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(original):
        raise ValueError("Choose a fresh run directory outside the original run")
    run = cp.read_json(original / "run.json")
    summary = cp.read_json(original / "summary.json")
    if (run["bundle_sha256"] != data.identity or run["smoke"] or summary["smoke"]
            or summary["status"] != "complete" or summary["stop_reason"] != "early_stopping"
            or run["identity"] != summary["identity"]):
        raise ValueError("Expected a completed early-stopped run on this input bundle")
    config = deepcopy(run["config"])
    validate_config(config)
    if config["split"] != data.split_settings:
        raise ValueError("Saved split settings differ from the input bundle")
    device = torch.device(device_name)
    source = deepcopy(run["initialization"])
    if overrides is None:
        dtype = cp.resolve_dtype(device, config["training"]["precision"])
        hashes = (cp.sha256(__file__), EXTENSION_CONTINUOUS_SHA256, ORIGINAL_CONTINUOUS_SHA256)
        if not any(run_identity(data, config, source, device, dtype, False, code_hash) == run["identity"]
                   for code_hash in hashes):
            raise ValueError("Original run identity does not match this code or runtime environment")
        config["continuous"]["max_epochs"] = None
    else:
        allowed_training = {"microbatch", "evaluation_batch", "precision", "gradient_checkpointing"}
        if (overrides.keys() - {"training", "continuous", "restart_lr_multiplier"}
                or overrides.get("training", {}).keys() - allowed_training
                or overrides.get("continuous", {}).keys() - config["continuous"].keys()):
            raise ValueError("Unsupported runtime extension override")
        config["training"].update(overrides.get("training", {}))
        config["continuous"]["max_epochs"] = None
        config["continuous"].update(overrides.get("continuous", {}))
        validate_config(config)
        dtype = cp.resolve_dtype(device, config["training"]["precision"])
        if (cp.read_json(original / "config.json") != run["config"]
                or cp.read_json(original / "splits.json") != {k: v.tolist() for k, v in data.split.items()}
                or cp.read_json(original / "taxonomy.json")["paths"] != [list(p) for p in data.taxonomy.paths]):
            raise ValueError("Parent config, split or taxonomy differs from the run contract")
    checkpoint = original / "last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Training checkpoint missing: {checkpoint}. Use the full training run, including weights.")
    checkpoint_hash = cp.sha256(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (state["identity"] != run["identity"] or state["epoch"] != summary["epochs_completed"]
            or state["next_position"] != 0 or state["stop_reason"] != "early_stopping"
            or state["best_epoch"] != summary["best_epoch"]
            or state["best_checkpoint"] != summary["selected_checkpoint"]
            or state["best_sha256"] != summary["selected_checkpoint_sha256"]):
        raise ValueError("Last checkpoint and completed summary disagree")
    best = (original / state["best_checkpoint"]).resolve()
    teacher_file = (original / "pseudo" / state["teacher"]["file"]).resolve()
    if (not best.is_relative_to(original / "checkpoints") or cp.sha256(best) != state["best_sha256"]
            or not teacher_file.is_relative_to(original / "pseudo")
            or cp.sha256(teacher_file) != state["teacher"]["sha256"]):
        raise ValueError("Best checkpoint or active teacher cache failed validation")

    source["early_stopping_extension"] = {"parent_run": str(original), "parent_identity": run["identity"],
                                          "last_checkpoint_sha256": checkpoint_hash, "epoch": state["epoch"]}
    if overrides is not None:
        multiplier = overrides.get("restart_lr_multiplier", 1.)
        if type(multiplier) not in (float, int) or not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("restart_lr_multiplier must be finite and positive")
        if config["continuous"]["max_epochs"] is not None and config["continuous"]["max_epochs"] <= state["epoch"]:
            raise ValueError("continuous.max_epochs must exceed the parent epoch")
        for group in state["optimizer"]["param_groups"]:
            group["lr"] *= multiplier
        source["early_stopping_extension"].update(
            runtime_transfer=True, restart_lr_multiplier=multiplier,
            parent_best_validation=summary["validation"])
        state["rebaseline_runtime"] = True
        state["rng"]["cuda"] = []
    identity = run_identity(data, config, source, device, dtype, False)
    state.update(identity=identity, bad_epochs=0, stop_reason=None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="ssl-extension-") as temporary:
        stage = Path(temporary) / "run"
        stage.mkdir()
        for name in ("checkpoints", "pseudo"):
            shutil.copytree(original / name, stage / name)
        for name in ("splits.json", "taxonomy.json", "initial_validation.json", "token_stats.json"):
            shutil.copyfile(original / name, stage / name)
        cp.write_json(stage / "run.json", {**run, "identity": identity, "config": config, "initialization": source})
        cp.write_json(stage / "config.json", config)
        cp.write_json(stage / "history.json", state["history"])
        cp.write_json(stage / "teacher_refreshes.json", state["refreshes"])
        cp.save_checkpoint(stage / "last.pt", state)
        stage.rename(output)
    return {"epoch": state["epoch"], "best_epoch": state["best_epoch"],
            "lr": [group["lr"] for group in state["optimizer"]["param_groups"]]}


def train(data, config, output, cache_dir, initial_run=None, device_name="cuda", smoke=False, resume=False):
    validate_config(config)
    if config["split"] != data.split_settings:
        raise ValueError("Split settings differ from the input bundle")
    output = Path(output)
    device = torch.device(device_name)
    t, c, s = qc.stage_config(config, True), config["continuous"], config["ssl"]
    cp.seed_runtime(config["seed"], t["cpu_threads"])
    dtype = cp.resolve_dtype(device, t["precision"])
    split = {k: v[:config["smoke"][k]] if smoke else v for k, v in data.split.items()}
    if resume:
        run = cp.read_json(output / "run.json")
        source = run["initialization"]
    else:
        if output.exists():
            raise FileExistsError(f"Run exists: {output}; resume or choose a new run ID")
        if initial_run is None:
            raise ValueError("A completed initial run is required")
        source = inspect_initial_run(data, config, initial_run)
        if output.resolve().is_relative_to(Path(source["initial_run"])):
            raise ValueError("New output must be outside the preserved initial run")
    code_hash = cp.sha256(__file__)
    identity = run_identity(data, config, source, device, dtype, smoke, code_hash)
    if resume:
        if run["identity"] != identity:
            legacy_hashes = [EXTENSION_CONTINUOUS_SHA256]
            if config["continuous"]["max_epochs"] is not None:
                legacy_hashes.append(ORIGINAL_CONTINUOUS_SHA256)
            for code_hash in legacy_hashes:
                identity = run_identity(data, config, source, device, dtype, smoke, code_hash)
                if run["identity"] == identity:
                    break
            else:
                raise ValueError("Resume config/data/code/environment changed; use a new run ID")
        if (output / "summary.json").exists():
            summary = cp.read_json(output / "summary.json")
            if (summary["identity"] != identity or cp.sha256(output / summary["selected_checkpoint"])
                    != summary["selected_checkpoint_sha256"]):
                raise ValueError("Completed run checkpoint changed")
            return summary
    else:
        output.mkdir(parents=True)
        (output / "checkpoints").mkdir()
        cp.write_json(output / "run.json", {"identity": identity, "bundle_sha256": data.identity,
                      "config": config, "initialization": source, "smoke": smoke})
        cp.write_json(output / "config.json", config)
        cp.write_json(output / "splits.json", {k: v.tolist() for k, v in split.items()})
        cp.write_json(output / "taxonomy.json", {"paths": data.taxonomy.paths, "classes_per_depth": data.taxonomy.sizes})
        shutil.copyfile(source["checkpoint"], output / "checkpoints/initial.pt")
        if cp.sha256(output / "checkpoints/initial.pt") != source["checkpoint_sha256"]:
            raise ValueError("Initial checkpoint changed during copying")
    model, tokenizer = qc.build_model(data, config, device, cache_dir)
    tokens, token_stats = qc.tokenize_queries(tokenizer, data, np.concatenate(list(split.values())), config["model"])
    optimizer = cp.optimizer_for(model, t)
    scheduler = scheduler_for(optimizer, c)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    last_path = output / "last.pt"
    if resume:
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("Resume training-state identity changed")
        model.load_state_dict(state.pop("model"), strict=True)
        optimizer.load_state_dict(state.pop("optimizer"))
        saved_scheduler, saved_scaler, rng_state = state.pop("scheduler"), state.pop("scaler"), state.pop("rng")
        rebaseline = state.pop("rebaseline_runtime", False)
        if cp.sha256(output / state["best_checkpoint"]) != state["best_sha256"]:
            raise ValueError("Resume best checkpoint changed")
        if rebaseline:
            # Evaluate the inherited best under the destination precision without replacing the last student's Parameters.
            student = {k: v.detach().to(device="cpu", copy=True) for k, v in model.state_dict().items()}
            weights = torch.load(output / state["best_checkpoint"], map_location="cpu", weights_only=True)
            model.load_state_dict(weights["model"], strict=True)
            del weights
            values = qc.score(model, tokenizer, tokens, split["valid"], device, dtype, t["evaluation_batch"])
            metrics, _ = qc.metrics_for(values, data.labels[split["valid"]], data.taxonomy, config["evaluation"])
            model.load_state_dict(student, strict=True)
            del student
            state.update(best_validation=metrics, best_key=[metrics["top1"], -metrics["nll"]],
                         stopping_best_top1=metrics["top1"], gradient_verified=False)
            state["transfer_validation"] = {"epoch": state["best_epoch"], "validation": metrics}
            scheduler = scheduler_for(optimizer, c)
            scheduler.step(metrics["top1"])
            if device.type == "cuda":
                torch.cuda.manual_seed_all(config["seed"])
            print(f"Re-evaluated epoch {state['best_epoch']} on destination: "
                  f"Top-1 {metrics['top1']:.2%} NLL {metrics['nll']:.4f}", flush=True)
        else:
            scheduler.load_state_dict(saved_scheduler)
            scaler.load_state_dict(saved_scaler)
        cp.restore_rng(rng_state)
        if rebaseline:
            cp.checkpoint_training(last_path, model, optimizer, scheduler, scaler, state)
    else:
        initial = torch.load(output / "checkpoints/initial.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(initial["model"], strict=True)
        del initial
        values = qc.score(model, tokenizer, tokens, split["valid"], device, dtype, t["evaluation_batch"])
        metrics, _ = qc.metrics_for(values, data.labels[split["valid"]], data.taxonomy, config["evaluation"])
        scheduler.step(metrics["top1"])
        state = {"identity": identity, "epoch": 0, "next_position": 0, "update": 0,
                 "successful_updates": 0, "skipped_updates": 0, "gradient_verified": False,
                 "ssl_backward_examples": 0, "ssl_successful_updates": 0, "history": [],
                 "initial_validation": metrics, "best_validation": metrics,
                 "best_key": [metrics["top1"], -metrics["nll"]], "best_epoch": 0,
                 "best_checkpoint": "checkpoints/initial.pt", "best_sha256": source["checkpoint_sha256"],
                 "best_used_ssl": source["used_ssl"], "stopping_best_top1": metrics["top1"],
                 "bad_epochs": 0, "teacher": None, "refreshes": [], "next_refresh_epoch": 0,
                 "epoch_totals": _epoch_totals(), "epoch_lr": None, "stop_reason": None,
                 "training_seconds": 0.}
        cp.write_json(output / "initial_validation.json", metrics)
        cp.write_json(output / "token_stats.json", token_stats)
        cp.checkpoint_training(last_path, model, optimizer, scheduler, scaler, state)
    started, carried = time.perf_counter(), state["training_seconds"]
    max_epochs = config["smoke"]["epochs"] if smoke else c["max_epochs"]

    def save():
        state["training_seconds"] = carried + time.perf_counter() - started
        cp.checkpoint_training(last_path, model, optimizer, scheduler, scaler, state)

    teacher = None
    epochs = count(state["epoch"]) if max_epochs is None else range(state["epoch"], max_epochs)
    for epoch in epochs:
        if state["stop_reason"] is not None:
            break
        if epoch >= state["next_refresh_epoch"]:
            optimizer.zero_grad(set_to_none=True)
            number = len(state["refreshes"])
            if state["teacher"] is not None and state["teacher"]["teacher_checkpoint_sha256"] == state["best_sha256"]:
                meta = state["teacher"]
                reused = True
            else:
                teacher, meta = _pseudo(data, config, output / "pseudo", output / state["best_checkpoint"],
                                        number, model, tokenizer, tokens, split["unlabeled"], device, dtype, code_hash)
                reused = False
            state["teacher"] = meta
            state["refreshes"].append({"before_epoch": epoch + 1, "reused": reused, **meta})
            state["next_refresh_epoch"] = epoch + c["teacher_refresh_epochs"]
            save()
            cp.write_json(output / "teacher_refreshes.json", state["refreshes"])
            print(f"teacher before epoch {epoch + 1}: accepted {meta['accepted']}/{meta['queries']} "
                  f"({meta['coverage']:.2%}), reused={reused}", flush=True)
        if teacher is None:
            meta = state["teacher"]
            target = output / "pseudo" / meta["file"]
            if cp.sha256(target) != meta["sha256"]:
                raise ValueError("Resume teacher cache hash changed")
            with np.load(target, allow_pickle=False) as values:
                np.testing.assert_array_equal(values["rows"], split["unlabeled"])
                teacher = torch.from_numpy(values["log_probs"].copy())
        rng = np.random.default_rng(config["seed"] + epoch)
        order = rng.permutation(split["train"])
        uorder = np.resize(rng.permutation(len(teacher)), len(order) * s["unlabeled_ratio"])
        if state["epoch_lr"] is None:
            state["epoch_lr"] = [g["lr"] for g in optimizer.param_groups]
        model.train()
        for start in range(state["next_position"], len(order), t["effective_batch"]):
            group = order[start:start + t["effective_batch"]]
            optimizer.zero_grad(set_to_none=True)
            sup, hard_total, kl_total = 0., 0., 0.
            for offset in range(0, len(group), t["microbatch"]):
                rows = group[offset:offset + t["microbatch"]]
                values = qc.forward_rows(model, tokenizer, tokens, rows, device, dtype)
                loss = model.category.loss(values, torch.as_tensor(data.labels[rows], device=device), config["loss"])[0]
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite supervised loss")
                weight = len(rows) / len(group)
                scaler.scale(loss * weight).backward()
                sup += float(loss.detach()) * weight
            ug = uorder[start * s["unlabeled_ratio"]:(start + len(group)) * s["unlabeled_ratio"]]
            selected = ug[teacher[ug].max(1).values.exp().numpy() >= s["confidence_threshold"]]
            ramp = min(1., (state["successful_updates"] + 1) / s["ramp_updates"]) if s["ramp_updates"] else 1.
            for offset in range(0, len(selected), t["microbatch"]):
                positions = selected[offset:offset + t["microbatch"]]
                rows = split["unlabeled"][positions]
                student = qc.forward_rows(model, tokenizer, tokens, rows, device, dtype, s["strong_review_count"])
                hard, kl = qc.ssl_terms(student, teacher[positions].to(device))
                # Preserve the baseline denominator: ALL sampled unlabeled rows.
                hard_loss, kl_loss = hard.sum() / len(ug), kl.sum() / len(ug)
                loss = ramp * (s["pseudo_weight"] * hard_loss + s["consistency_weight"] * kl_loss)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite SSL loss")
                scaler.scale(loss).backward()
                hard_total += float(hard_loss.detach())
                kl_total += float(kl_loss.detach())
            scaler.unscale_(optimizer)
            norms = {k: cp.gradient_norm(model, k + ".") for k in ("backbone", "category")}
            finite = all(math.isfinite(v) for v in norms.values())
            if not finite and not scaler.is_enabled():
                raise FloatingPointError("Non-finite backbone/head gradients")
            if finite and not state["gradient_verified"] and not all(v > 0 for v in norms.values()):
                raise RuntimeError("Loss does not reach backbone and category head")
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= before:
                state["successful_updates"] += 1
                state["gradient_verified"] = state["gradient_verified"] or finite
                state["ssl_successful_updates"] += int(len(selected) > 0)
            else:
                state["skipped_updates"] += 1
            state["ssl_backward_examples"] += len(selected)
            totals = state["epoch_totals"]
            for key, value in (("supervised", sup), ("pseudo", hard_total), ("kl", kl_total)):
                totals[key] += value * len(group)
            totals["queries"] += len(group)
            totals["accepted"] += len(selected)
            state.update(epoch=epoch, next_position=start + len(group), update=state["update"] + 1)
            if state["update"] == 1 or state["update"] % t["log_every_updates"] == 0:
                epoch_label = str(epoch + 1) if max_epochs is None else f"{epoch + 1}/{max_epochs}"
                print(f"epoch {epoch_label} update {state['update']} | sup {sup:.4f} "
                      f"pseudo {hard_total:.4f} KL {kl_total:.4f} accepted {len(selected)} "
                      f"lr {[g['lr'] for g in optimizer.param_groups]}", flush=True)
            if state["update"] % t["checkpoint_every_updates"] == 0 or state["next_position"] == len(order):
                save()
        if not state["gradient_verified"]:
            raise RuntimeError("No successful finite training update")
        values = qc.score(model, tokenizer, tokens, split["valid"], device, dtype, t["evaluation_batch"])
        metrics, _ = qc.metrics_for(values, data.labels[split["valid"]], data.taxonomy, config["evaluation"])
        key = [metrics["top1"], -metrics["nll"]]
        if tuple(key) > tuple(state["best_key"]):
            best = f"checkpoints/epoch_{epoch + 1:04d}.pt"
            cp.save_checkpoint(output / best, {"model": model.state_dict(), "epoch": epoch + 1, "identity": identity})
            state.update(best_epoch=epoch + 1, best_key=key, best_validation=metrics, best_checkpoint=best,
                         best_sha256=cp.sha256(output / best),
                         best_used_ssl=source["used_ssl"] or state["ssl_successful_updates"] > 0)
        if metrics["top1"] > state["stopping_best_top1"] + c["min_delta"]:
            state.update(stopping_best_top1=metrics["top1"], bad_epochs=0)
        else:
            state["bad_epochs"] += 1
        scheduler.step(metrics["top1"])
        totals = state["epoch_totals"]
        state["history"].append({"epoch": epoch + 1, "validation": metrics, "lr": state["epoch_lr"],
            "next_lr": [g["lr"] for g in optimizer.param_groups], "bad_epochs": state["bad_epochs"],
            "training": {**{k: totals[k] / totals["queries"] for k in ("supervised", "pseudo", "kl")},
                         "queries": totals["queries"], "accepted": totals["accepted"]},
            "teacher_sha256": state["teacher"]["teacher_checkpoint_sha256"]})
        state.update(epoch=epoch + 1, next_position=0, epoch_totals=_epoch_totals(), epoch_lr=None)
        if state["bad_epochs"] >= c["early_stopping_patience"]:
            state["stop_reason"] = "early_stopping"
        elif max_epochs is not None and state["epoch"] >= max_epochs:
            state["stop_reason"] = "max_epochs"
        save()
        cp.write_json(output / "history.json", state["history"])
        _prune_best(output, state["best_checkpoint"])
        print(f"validation epoch {epoch + 1}: Top-1 {metrics['top1']:.2%} Top-3 {metrics['top3']:.2%} "
              f"NLL {metrics['nll']:.4f} | best epoch {state['best_epoch']} | "
              f"patience {state['bad_epochs']}/{c['early_stopping_patience']}", flush=True)
    # last.pt retains the LAST student's optimizer state; best is for inference.
    weights = torch.load(output / state["best_checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(weights["model"], strict=True)
    del weights
    values = qc.score(model, tokenizer, tokens, split["valid"], device, dtype, t["evaluation_batch"])
    metrics, per_class = qc.metrics_for(values, data.labels[split["valid"]], data.taxonomy, config["evaluation"])
    np.testing.assert_allclose([metrics["top1"], metrics["nll"]],
                               [state["best_validation"]["top1"], state["best_validation"]["nll"]], rtol=1e-6, atol=1e-7)
    np.savez_compressed(output / "validation_predictions.npz", rows=split["valid"],
                        labels=data.labels[split["valid"]], log_probs=values.numpy())
    cp.write_json(output / "per_class.json", per_class)
    stage = ("initial_ssl" if state["best_epoch"] == 0 else "continuous_ssl") if state["best_used_ssl"] else "supervised"
    summary = {"status": "complete", "identity": identity, "smoke": smoke, "selected_stage": stage,
               "selected_checkpoint": state["best_checkpoint"], "selected_checkpoint_sha256": state["best_sha256"],
               "best_epoch": state["best_epoch"], "epochs_completed": state["epoch"],
               "stop_reason": state["stop_reason"], "split_sizes": {k: len(v) for k, v in split.items()},
               "validation": metrics, "initial_validation": state["initial_validation"],
               "successful_updates": state["successful_updates"], "skipped_updates": state["skipped_updates"],
               "gradient_verified": state["gradient_verified"], "ssl_backward_examples": state["ssl_backward_examples"],
               "ssl_successful_updates": state["ssl_successful_updates"],
               "teacher_refreshes": state["refreshes"], "seconds": state["training_seconds"],
               "scope": "Continuation development validation used for selection; unlabeled test used transductively; not independent retrieval evaluation or OOF."}
    if "transfer_validation" in state:
        summary["transfer_validation"] = state["transfer_validation"]
    cp.write_json(output / "history.json", state["history"])
    cp.write_json(output / "teacher_refreshes.json", state["refreshes"])
    cp.write_json(output / "summary.json", summary)
    return summary


def smoke_config(config):
    result = deepcopy(config)
    result["ssl"]["confidence_threshold"] = 0.000001
    return result
