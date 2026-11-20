"""Review-only query classification and offline-teacher self-training.

No catalog text, gold item ID or category text is passed to the encoder.
Taxonomy/loss/checkpoint utilities live in the shared category_hierarchy module.
"""

from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError, version
import math
from pathlib import Path, PurePosixPath
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import category_hierarchy as cp


def validate_config(config):
    cp.validate_runtime_config(config)
    s, m, loss = config["ssl"], config["model"], config["loss"]
    if (type(config["seed"]) is not int or type(config["split"]["seed"]) is not int
            or type(config["split"]["validation_count"]) is not int or config["split"]["validation_count"] < 1):
        raise ValueError("Invalid split/seed settings")
    if config["method"] not in cp.METHODS or m["reviews_per_query"] != 5:
        raise ValueError("Expected one supported method and five input reviews")
    if (len(loss["level_weights"]) != 3 or any(not math.isfinite(w) or w < 0 for w in loss["level_weights"])
            or sum(loss["level_weights"]) <= 0 or not math.isfinite(loss["ancestor_weight"])
            or loss["ancestor_weight"] < 0 or (config["method"] != "marginal" and loss["ancestor_weight"] != 0)):
        raise ValueError("Invalid hierarchical supervised loss")
    for key in ("rounds", "epochs", "unlabeled_ratio", "strong_review_count"):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError(f"ssl.{key} must be a positive integer")
    if (type(s["enabled"]) is not bool or not 0 < s["confidence_threshold"] <= 1
            or s["strong_review_count"] > 5 or type(s["ramp_updates"]) is not int or s["ramp_updates"] < 0
            or not math.isfinite(s["learning_rate_multiplier"]) or s["learning_rate_multiplier"] <= 0
            or any(not math.isfinite(s[k]) or s[k] < 0 for k in ("pseudo_weight", "consistency_weight"))
            or s["pseudo_weight"] + s["consistency_weight"] <= 0
            or type(config["smoke"]["unlabeled"]) is not int or config["smoke"]["unlabeled"] < 1):
        raise ValueError("Invalid SSL settings")


class QueryCategoryInputs:
    def __init__(self, root):
        self.root = Path(root).resolve()
        manifest = cp.read_json(self.root / "input_manifest.json")
        if manifest["schema_version"] != "query-category-ssl-v1":
            raise ValueError("Unsupported query SSL bundle")
        for name, expected in manifest["sha256"].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                raise ValueError("Unsafe bundle path")
            if cp.sha256(self.root / name) != expected:
                raise ValueError("Bundle hash mismatch: " + name)
        self.identity = cp.sha256(self.root / "input_manifest.json")
        self.split_settings = manifest["split_settings"]
        self.queries = cp.read_json(self.root / "input/queries.json")
        self.taxonomy = cp.PathTaxonomy(cp.read_json(self.root / "input/taxonomy.json")["paths"])
        self.labels = np.asarray(cp.read_json(self.root / "input/labels.json"), dtype=np.int64)
        self.split = {k: np.asarray(v, dtype=np.int64)
                      for k, v in cp.read_json(self.root / "input/splits.json").items()}
        n = len(self.labels)
        if (self.labels.ndim != 1 or n != manifest["labeled_count"] or len(self.queries) != manifest["query_count"]
                or np.any((self.labels < 0) | (self.labels >= self.taxonomy.sizes[-1]))
                or set(self.split) != {"train", "valid", "unlabeled"}
                or {k: len(v) for k, v in self.split.items()} != manifest["split_sizes"]
                or any(v.ndim != 1 or not len(v) for v in self.split.values())
                or len({q["query_id"] for q in self.queries}) != len(self.queries)
                or any(set(q) != {"query_id", "reviews"} or not isinstance(q["query_id"], str)
                       or len(q["reviews"]) != 5 or any(not isinstance(r, str) or not r.strip() for r in q["reviews"])
                       for q in self.queries)):
            raise ValueError("Invalid query-only input/label contract")
        np.testing.assert_array_equal(np.sort(np.r_[self.split["train"], self.split["valid"]]), np.arange(n))
        np.testing.assert_array_equal(self.split["unlabeled"], np.arange(n, len(self.queries)))
        for key in ("train", "valid"):
            if len(np.unique(self.labels[self.split[key]])) != self.taxonomy.sizes[-1]:
                raise ValueError("Every category must occur in both labeled partitions")


class QueryPathClassifier(nn.Module):
    def __init__(self, backbone, taxonomy, settings, method):
        super().__init__()
        self.backbone = backbone
        self.category = cp.PathHead(backbone.config.hidden_size, taxonomy, settings, method)
        self.pooling = settings["pooling"]

    def forward(self, batch):
        shape = batch["input_ids"].shape  # [B,R,L], R=5, or 4 for an SSL view.
        if len(shape) != 3 or not 1 <= shape[1] <= 5:
            raise ValueError("Expected [query,review,token] input")
        flat = {k: v.reshape(shape[0] * shape[1], shape[2]) for k, v in batch.items()}
        hidden = self.backbone(**flat).last_hidden_state  # [B*R,L,H]
        if self.pooling == "cls":
            pooled = hidden[:, 0].float()
        else:
            mask = flat["attention_mask"].unsqueeze(-1)
            pooled = (hidden.float() * mask).sum(1) / mask.sum(1)
        query = pooled.reshape(shape[0], shape[1], -1).mean(1)  # [B,H], gradients to all R reviews.
        return self.category(query)  # [B,leaf_count] normalized joint log probabilities.


def build_model(data, config, device, cache_dir):
    from transformers import AutoModel, AutoTokenizer
    settings = config["model"]
    kwargs = {"revision": settings["revision"], "cache_dir": str(cache_dir), "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(settings["model_id"], use_fast=True, **kwargs)
    backbone = AutoModel.from_pretrained(settings["model_id"], **kwargs)
    if settings["max_length"] > backbone.config.max_position_embeddings:
        raise ValueError("max_length exceeds backbone position limit")
    if config["training"]["gradient_checkpointing"]:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = QueryPathClassifier(backbone, data.taxonomy, settings, config["method"]).to(device)
    if not all(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Expected full-backbone fine-tuning")
    return model, tokenizer


def tokenize_queries(tokenizer, data, rows, settings):
    tokens, lengths = {}, []
    for start in range(0, len(rows), 128):
        selected = rows[start:start + 128]
        texts = [text for row in selected for text in data.queries[int(row)]["reviews"]]
        encoded = tokenizer(texts, padding=False, truncation=False, return_token_type_ids=False, verbose=False)
        records = []
        for pos, text in enumerate(texts):
            record = {k: v[pos] for k, v in encoded.items()}
            lengths.append(len(record["input_ids"]))
            if len(record["input_ids"]) > settings["max_length"]:
                record = dict(tokenizer(text, truncation=True, max_length=settings["max_length"],
                                        return_token_type_ids=False))
            records.append(record)
        for pos, row in enumerate(selected):
            tokens[int(row)] = records[pos * 5:(pos + 1) * 5]
    lengths = np.asarray(lengths).reshape(-1, 5)
    return tokens, {"queries": len(rows), "reviews": int(lengths.size),
                    "truncated_reviews": int((lengths > settings["max_length"]).sum()),
                    "queries_with_truncation": int((lengths > settings["max_length"]).any(1).sum()),
                    "review_length_percentiles": dict(zip(("p50", "p95", "p99", "max"),
                                                           map(float, np.percentile(lengths, [50, 95, 99, 100]))))}


def forward_rows(model, tokenizer, tokens, rows, device, dtype, review_count=5):
    selected = []
    for row in rows:
        indices = torch.randperm(5)[:review_count].tolist() if review_count < 5 else range(5)
        selected.extend(tokens[int(row)][i] for i in indices)
    batch = tokenizer.pad(selected, padding=True, pad_to_multiple_of=8, return_tensors="pt")
    batch = {k: v.reshape(len(rows), review_count, -1).to(device) for k, v in batch.items()}
    context = torch.autocast(device_type=device.type, dtype=dtype) if dtype != torch.float32 else nullcontext()
    with context:
        result = model(batch)
    return result.float()


@torch.inference_mode()
def score(model, tokenizer, tokens, rows, device, dtype, batch_size):
    model.eval()
    result = torch.empty((len(rows), model.category.sizes[-1]), dtype=torch.float32)
    order = sorted(range(len(rows)), key=lambda i: max(len(r["input_ids"]) for r in tokens[int(rows[i])]))
    for start in range(0, len(rows), batch_size):
        positions = order[start:start + batch_size]
        result[positions] = forward_rows(model, tokenizer, tokens, rows[positions], device, dtype).cpu()
    if not torch.isfinite(result).all():
        raise FloatingPointError("Non-finite query probabilities")
    torch.testing.assert_close(result.logsumexp(1), torch.zeros(len(rows)), rtol=0, atol=1e-5)
    return result


def metrics_for(values, labels, taxonomy, settings):
    result, per_class = cp.classification_metrics(values, labels, taxonomy, settings)
    result["queries"] = result.pop("examples")
    confidence, guesses = values.max(1)
    confidence = confidence.exp().numpy()
    correct = guesses.numpy() == np.asarray(labels)
    result["fixed_confidence_policies"] = [
        {"threshold": threshold, "accepted": int((confidence >= threshold).sum()),
         "coverage": float((confidence >= threshold).mean()),
         "observed_precision": float(correct[confidence >= threshold].mean()) if np.any(confidence >= threshold) else None}
        for threshold in settings.get("confidence_thresholds", [0.5, 0.7, 0.8, 0.9, 0.95, 0.99])]
    return result, per_class


def ssl_terms(student, teacher):
    """Per-example losses. Teacher [B,C] is detached even for direct API callers."""
    teacher = teacher.detach().float()
    pseudo = F.nll_loss(student, teacher.argmax(1), reduction="none")
    consistency = (teacher.exp() * (teacher - student)).sum(1)  # KL(p_teacher || p_student).
    return pseudo, consistency


def runtime_versions():
    result = {}
    for name in ("torch", "transformers", "numpy", "tokenizers", "huggingface_hub", "sentencepiece", "protobuf"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def stage_config(config, ssl):
    t = dict(config["training"])
    if ssl:
        t["epochs"] = config["ssl"]["epochs"]
        for key in ("backbone_learning_rate", "head_learning_rate"):
            t[key] *= config["ssl"]["learning_rate_multiplier"]
    return t


def fit_stage(data, config, split, output, cache_dir, device_name, smoke=False, resume=False,
              parent=None, pseudo_path=None):
    """One supervised/SSL stage. Checkpoint only at optimizer boundaries."""
    validate_config(config)
    output = Path(output)
    device = torch.device(device_name)
    ssl = pseudo_path is not None
    t = stage_config(config, ssl)
    cp.seed_runtime(config["seed"], t["cpu_threads"])
    dtype = cp.resolve_dtype(device, t["precision"])
    versions = runtime_versions()
    identity = cp.digest({"bundle": data.identity, "config": config, "split": {k: v.tolist() for k, v in split.items()},
                          "smoke": smoke, "parent": cp.sha256(parent) if parent else None,
                          "pseudo": cp.sha256(pseudo_path) if ssl else None,
                          "device": device.type, "dtype": str(dtype), "versions": versions,
                          "code": cp.sha256(__file__), "head_code": cp.sha256(cp.__file__)})
    if output.exists() and not resume:
        raise FileExistsError(f"Run exists: {output}; resume or use a new run ID")
    if resume and (output / "summary.json").is_file():
        summary = cp.read_json(output / "summary.json")
        if summary["identity"] != identity or cp.sha256(output / "best.pt") != summary["best_sha256"]:
            raise ValueError("Completed stage identity/checkpoint changed")
        return summary
    if resume and not (output / "last.pt").is_file():
        raise FileNotFoundError("Resume requires stage last.pt")
    train, valid = split["train"], split["valid"]
    teacher = None
    if ssl:
        with np.load(pseudo_path, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"], split["unlabeled"])
            teacher = torch.from_numpy(f["log_probs"].copy())
        if teacher.shape != (len(split["unlabeled"]), data.taxonomy.sizes[-1]) or not torch.isfinite(teacher).all():
            raise ValueError("Invalid teacher probabilities")
        torch.testing.assert_close(teacher.logsumexp(1), torch.zeros(len(teacher)), rtol=0, atol=1e-5)
    model, tokenizer = build_model(data, config, device, cache_dir)
    if parent and not resume:
        saved = torch.load(parent, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"], strict=True)
        del saved
    needed = np.r_[train, valid, split["unlabeled"]] if ssl else np.r_[train, valid]
    tokens, token_stats = tokenize_queries(tokenizer, data, needed, config["model"])
    optimizer = cp.optimizer_for(model, t)
    epochs = config["smoke"]["epochs"] if smoke else t["epochs"]
    total_updates = math.ceil(len(train) / t["effective_batch"]) * epochs
    scheduler = cp.scheduler_for(optimizer, total_updates, t["warmup_fraction"])
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    if resume:
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("Resume data/config/code/environment identity changed")
        model.load_state_dict(state.pop("model"), strict=True)
        optimizer.load_state_dict(state.pop("optimizer"))
        scheduler.load_state_dict(state.pop("scheduler"))
        scaler.load_state_dict(state.pop("scaler"))
        cp.restore_rng(state.pop("rng"))
    else:
        output.mkdir(parents=True, exist_ok=False)
        state = {"identity": identity, "epoch": 0, "next_position": 0, "update": 0, "successful_updates": 0,
                 "skipped_updates": 0, "gradient_verified": False, "best_epoch": None, "best_key": None,
                 "history": [], "training_seconds": 0., "ssl_backward_examples": 0}
        cp.write_json(output / "config.json", config)
        cp.write_json(output / "token_stats.json", token_stats)
        cp.checkpoint_training(output / "last.pt", model, optimizer, scheduler, scaler, state)
    started, carried = time.perf_counter(), state["training_seconds"]
    print(f"{output.name}: {'SSL' if ssl else 'supervised'} | {device} {dtype} | "
          f"train {len(train)}, valid {len(valid)} | {total_updates} updates | batch unit=query", flush=True)
    for epoch in range(state["epoch"], epochs):
        rng = np.random.default_rng(config["seed"] + epoch)
        order = rng.permutation(train)
        if ssl:
            uorder = np.resize(rng.permutation(len(teacher)), len(train) * config["ssl"]["unlabeled_ratio"])
        model.train()
        for start in range(state["next_position"], len(order), t["effective_batch"]):
            group = order[start:start + t["effective_batch"]]
            optimizer.zero_grad(set_to_none=True)
            total_sup, total_hard, total_kl, accepted = 0., 0., 0., 0
            for offset in range(0, len(group), t["microbatch"]):
                rows = group[offset:offset + t["microbatch"]]
                values = forward_rows(model, tokenizer, tokens, rows, device, dtype)
                loss = model.category.loss(values, torch.as_tensor(data.labels[rows], device=device), config["loss"])[0]
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite supervised loss")
                weight = len(rows) / len(group)
                scaler.scale(loss * weight).backward()
                total_sup += float(loss.detach()) * weight
            ramp = 0.
            if ssl:
                s = config["ssl"]
                ramp = min(1., (state["successful_updates"] + 1) / s["ramp_updates"]) if s["ramp_updates"] else 1.
                ug = uorder[start * s["unlabeled_ratio"]:(start + len(group)) * s["unlabeled_ratio"]]
                keep = teacher[ug].max(1).values.exp().numpy() >= s["confidence_threshold"]
                selected = ug[keep]
                accepted = len(selected)
                for offset in range(0, len(selected), t["microbatch"]):
                    positions = selected[offset:offset + t["microbatch"]]
                    rows = split["unlabeled"][positions]
                    student = forward_rows(model, tokenizer, tokens, rows, device, dtype, s["strong_review_count"])
                    hard, kl = ssl_terms(student, teacher[positions].to(device))
                    # Masked loss divided by ALL sampled unlabeled queries, not
                    # only accepted queries. Low coverage gives a weaker signal.
                    hard_loss, kl_loss = hard.sum() / len(ug), kl.sum() / len(ug)
                    loss = ramp * (s["pseudo_weight"] * hard_loss + s["consistency_weight"] * kl_loss)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite SSL loss")
                    scaler.scale(loss).backward()
                    total_hard += float(hard_loss.detach())
                    total_kl += float(kl_loss.detach())
                state["ssl_backward_examples"] += accepted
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
                scheduler.step()
                state["successful_updates"] += 1
                state["gradient_verified"] = state["gradient_verified"] or finite
            else:
                state["skipped_updates"] += 1
            state.update(epoch=epoch, next_position=start + len(group), update=state["update"] + 1,
                         training_seconds=carried + time.perf_counter() - started)
            if state["update"] == 1 or state["update"] % t["log_every_updates"] == 0:
                print(f"{output.name} epoch {epoch + 1} update {state['update']}/{total_updates} | "
                      f"sup {total_sup:.4f} pseudo {total_hard:.4f} KL {total_kl:.4f} ramp {ramp:.3f} "
                      f"accepted {accepted} | skips {state['skipped_updates']} | "
                      f"{state['training_seconds'] / 60:.1f} min", flush=True)
            if state["update"] % t["checkpoint_every_updates"] == 0 or state["next_position"] == len(order):
                cp.checkpoint_training(output / "last.pt", model, optimizer, scheduler, scaler, state)
        if not state["gradient_verified"]:
            raise RuntimeError("No successful finite training update")
        values = score(model, tokenizer, tokens, valid, device, dtype, t["evaluation_batch"])
        metrics, _ = metrics_for(values, data.labels[valid], data.taxonomy, config["evaluation"])
        state["history"].append({"epoch": epoch + 1, "validation": metrics})
        key = [metrics["top1"], -metrics["nll"]]
        if state["best_key"] is None or tuple(key) > tuple(state["best_key"]):
            cp.save_checkpoint(output / "best.pt", {"model": model.state_dict(), "epoch": epoch + 1, "identity": identity})
            state.update(best_epoch=epoch + 1, best_key=key)
        state.update(epoch=epoch + 1, next_position=0, training_seconds=carried + time.perf_counter() - started)
        cp.checkpoint_training(output / "last.pt", model, optimizer, scheduler, scaler, state)
        cp.write_json(output / "history.json", state["history"])
        print(f"{output.name} validation Top-1 {metrics['top1']:.2%}, Top-3 {metrics['top3']:.2%} "
              f"prefix {metrics['prefix_top1']} | best epoch {state['best_epoch']}", flush=True)
    del optimizer, scheduler
    saved = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"], strict=True)
    del saved
    values = score(model, tokenizer, tokens, valid, device, dtype, t["evaluation_batch"])
    metrics, per_class = metrics_for(values, data.labels[valid], data.taxonomy, config["evaluation"])
    expected = state["history"][state["best_epoch"] - 1]["validation"]
    np.testing.assert_allclose([metrics["top1"], metrics["nll"]], [expected["top1"], expected["nll"]], rtol=1e-6, atol=1e-7)
    np.savez_compressed(output / "validation_predictions.npz", rows=valid, labels=data.labels[valid], log_probs=values.numpy())
    cp.write_json(output / "per_class.json", per_class)
    summary = {"status": "complete", "identity": identity, "smoke": smoke, "ssl": ssl,
               "best_epoch": state["best_epoch"], "best_sha256": cp.sha256(output / "best.pt"),
               "gradient_verified": state["gradient_verified"], "successful_updates": state["successful_updates"],
               "skipped_updates": state["skipped_updates"], "ssl_backward_examples": state["ssl_backward_examples"],
               "validation": metrics, "precision": str(dtype), "versions": versions,
               "seconds_across_invocations": carried + time.perf_counter() - started}
    cp.write_json(output / "summary.json", summary)
    if not t["keep_completed_resume_checkpoint"]:
        (output / "last.pt").unlink()
    return summary


def predict_checkpoint(data, config, checkpoint, rows, cache_dir, device_name):
    cp.seed_runtime(config["seed"], config["training"]["cpu_threads"])
    device = torch.device(device_name)
    dtype = cp.resolve_dtype(device, config["training"]["precision"])
    model, tokenizer = build_model(data, config, device, cache_dir)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"], strict=True)
    del saved
    tokens, _ = tokenize_queries(tokenizer, data, rows, config["model"])
    values = score(model, tokenizer, tokens, rows, device, dtype, config["training"]["evaluation_batch"])
    return values


def make_pseudo_cache(data, config, checkpoint, rows, output, cache_dir, device_name):
    output = Path(output)
    meta_path = output.with_suffix(".json")
    identity = cp.digest({"bundle": data.identity, "config": config, "rows": rows.tolist(),
                          "teacher": cp.sha256(checkpoint), "code": cp.sha256(__file__),
                          "head_code": cp.sha256(cp.__file__), "device": device_name, "versions": runtime_versions()})
    if meta_path.exists():
        meta = cp.read_json(meta_path)
        if meta["identity"] != identity or cp.sha256(output) != meta["sha256"]:
            raise ValueError("Pseudo cache identity/hash changed")
        return meta
    values = predict_checkpoint(data, config, checkpoint, rows, cache_dir, device_name)
    confidence, guesses = values.max(1)
    keep = confidence.exp().numpy() >= config["ssl"]["confidence_threshold"]
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, rows=rows, log_probs=values.numpy())
    temporary.replace(output)
    meta = {"identity": identity, "sha256": cp.sha256(output), "queries": len(rows), "accepted": int(keep.sum()),
            "coverage": float(keep.mean()), "confidence_threshold": config["ssl"]["confidence_threshold"],
            "accepted_per_leaf": np.bincount(guesses.numpy()[keep], minlength=data.taxonomy.sizes[-1]).tolist(),
            "teacher_checkpoint_sha256": cp.sha256(checkpoint),
            "scope": "Predictions on unlabeled queries, not verified category labels."}
    cp.write_json(meta_path, meta)
    return meta


def run_experiment(data, config, output, cache_dir, device_name="cuda", smoke=False, resume=False):
    validate_config(config)
    if config["split"] != data.split_settings or config["split"]["validation_count"] != len(data.split["valid"]):
        raise ValueError("Config split differs from packaged split; rebuild the bundle")
    output = Path(output)
    split = {k: v[:config["smoke"][k]] if smoke else v for k, v in data.split.items()}
    identity = cp.digest({"bundle": data.identity, "config": config, "smoke": smoke,
                          "code": cp.sha256(__file__), "head_code": cp.sha256(cp.__file__)})
    if output.exists():
        if not resume:
            raise FileExistsError(f"Run exists: {output}; resume or use a new run ID")
        if cp.read_json(output / "run.json")["identity"] != identity:
            raise ValueError("Run data/config/code changed; use a new run ID")
    else:
        output.mkdir(parents=True, exist_ok=False)
        cp.write_json(output / "run.json", {"identity": identity, "config": config, "smoke": smoke,
                                            "bundle_sha256": data.identity})
        cp.write_json(output / "splits.json", {k: v.tolist() for k, v in split.items()})
        cp.write_json(output / "taxonomy.json", {"paths": data.taxonomy.paths, "classes_per_depth": data.taxonomy.sizes})
    folder = output / "supervised"
    initial = fit_stage(data, config, split, folder, cache_dir, device_name, smoke, resume and folder.exists())
    selected, best = "supervised", initial
    stages = {selected: initial}
    rounds = []
    for index in range(config["ssl"]["rounds"] if config["ssl"]["enabled"] else 0):
        name = f"ssl_{index + 1:02d}"
        parent = output / selected / "best.pt"
        pseudo_path = output / f"{name}_pseudo.npz"
        meta = make_pseudo_cache(data, config, parent, split["unlabeled"], pseudo_path, cache_dir, device_name)
        rounds.append({"round": index + 1, "teacher_stage": selected, "pseudo": meta})
        print(f"{name}: pseudo accepted {meta['accepted']}/{meta['queries']} ({meta['coverage']:.2%})", flush=True)
        if not meta["accepted"]:
            rounds[-1]["status"] = "skipped_no_confident_pseudo_labels"
            break
        folder = output / name
        stage = fit_stage(data, config, split, folder, cache_dir, device_name, smoke,
                          resume and folder.exists(), parent, pseudo_path)
        stages[name] = stage
        previous_selected = selected
        if (stage["validation"]["top1"], -stage["validation"]["nll"]) > (best["validation"]["top1"], -best["validation"]["nll"]):
            selected, best = name, stage
        rounds[-1].update(status="complete", selected_stage_after_round=selected)
        if selected == previous_selected:
            # Same teacher/data/seed/settings would just repeat this round.
            rounds[-1]["stop_reason"] = "no_validation_improvement"
            break
    summary = {"status": "complete", "identity": identity, "selected_stage": selected,
               "selected_checkpoint": f"{selected}/best.pt", "selected_checkpoint_sha256": best["best_sha256"],
               "smoke": smoke, "split_sizes": {k: len(v) for k, v in split.items()},
               "validation": best["validation"], "stages": stages, "ssl_rounds": rounds,
               "scope": "18k/2k development experiment; validation used for epoch/round/threshold selection. "
                        "Not an independent retrieval holdout; unlabeled test queries used transductively for SSL."}
    cp.write_json(output / "summary.json", summary)
    return summary


def export_predictions(data, run_dir, cache_dir, device_name="cuda"):
    run_dir = Path(run_dir)
    run = cp.read_json(run_dir / "run.json")
    summary = cp.read_json(run_dir / "summary.json")
    if run["bundle_sha256"] != data.identity or summary["identity"] != run["identity"]:
        raise ValueError("Run/bundle identity mismatch")
    if summary["smoke"]:
        raise ValueError("Smoke weights must not be used for a full query label export")
    checkpoint = run_dir / summary["selected_checkpoint"]
    if cp.sha256(checkpoint) != summary["selected_checkpoint_sha256"]:
        raise ValueError("Selected checkpoint hash mismatch")
    config = run["config"]
    rows = np.arange(len(data.queries))
    values = predict_checkpoint(data, config, checkpoint, rows, cache_dir, device_name)
    ranked = values.argsort(dim=1, descending=True, stable=True)[:, :min(3, values.shape[1])]
    guesses = ranked[:, 0].numpy()
    conf = values.max(1).values.exp().numpy()
    roles = {int(row): name for name, ids in data.split.items() for row in ids}
    # Deliberately export predictions for labeled rows too, never gold overrides.
    ssl_used = summary["selected_stage"] != "supervised"
    records = [{"query_id": q["query_id"], "split": roles[i], "predicted_leaf_id": int(guesses[i]),
                "predicted_category_path": " > ".join(data.taxonomy.paths[guesses[i]]),
                "confidence": float(conf[i]), "top3_leaf_ids": ranked[i].tolist(),
                "in_sample": roles[i] == "train", "in_unlabeled_ssl_pool": roles[i] == "unlabeled" and config["ssl"]["enabled"],
                "selected_model_used_ssl": ssl_used}
               for i, q in enumerate(data.queries)]
    cp.write_json(run_dir / "query_predictions.json", records)
    temporary = run_dir / "query_predictions.tmp.npz"
    np.savez_compressed(temporary, rows=rows, log_probs=values.numpy())
    temporary.replace(run_dir / "query_predictions.npz")
    receipt = {"queries": len(rows), "checkpoint_sha256": cp.sha256(checkpoint),
               "json_sha256": cp.sha256(run_dir / "query_predictions.json"),
               "npz_sha256": cp.sha256(run_dir / "query_predictions.npz"),
               "scope": "Train rows are in-sample, valid rows used for selection, test rows transductive if SSL trained; not OOF."}
    cp.write_json(run_dir / "prediction_receipt.json", receipt)
    return receipt
