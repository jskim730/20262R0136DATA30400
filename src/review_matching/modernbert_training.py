"""Full-parameter ModernBERT training and resumable pair scoring."""

from contextlib import nullcontext
import hashlib
import math
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .category_hierarchy import capture_rng, restore_rng, save_checkpoint
from .contriever_maxsim_data import fingerprint
from .contriever_maxsim_training import log
from .dense_experiment import resolve
from .encoder_data import file_sha256, product_text, query_texts
from .maxsim_experiment import atomic_npz
from .modernbert_candidates import save_json
from .reranker_zero_shot import load_reranker, score_block, text_lengths


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def score_cache_identity(items, offsets, shape, settings, identity):
    return fingerprint([identity, list(shape), array_digest(items), array_digest(offsets), settings])


def amp(device, precision):
    if precision == "float32":
        return nullcontext()
    if (precision != "bfloat16" or device.type != "cuda"
            or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 requires a compatible CUDA GPU; select float32 for CPU")
    return torch.autocast(device.type, dtype=torch.bfloat16)


def load_model(spec, cache_dir, device, offline, gradient_checkpointing=False):
    snapshot = snapshot_download(spec["id"], revision=spec["revision"], cache_dir=str(resolve(cache_dir)),
                                 local_files_only=offline, allow_patterns=["*.json", "model.safetensors"])
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    if spec["max_length"] > tokenizer.model_max_length:
        raise ValueError("Pair length exceeds the tokenizer limit")
    model = load_reranker(snapshot, torch.float32, device)
    if model.config.model_type != "modernbert" or model.config.num_labels != 1:
        raise ValueError("Expected ModernBERT with its single-score head")
    if device.type == "cpu":
        model.config.reference_compile = False
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tokenizer


def sample_group(negatives, gold, query_row, epoch, seed, settings):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, int(query_row)]))
    group = [gold]
    for first, last, count in settings["negative_buckets"]:
        pool = negatives[first - 1:last]
        if first > 100 and len(pool) < count:
            start, end = settings["deep_fallback"]
            pool = np.concatenate((pool, negatives[start - 1:end]))
        group.extend(rng.choice(pool, size=count, replace=False))
    group = rng.permutation(np.array(group, dtype=np.int32))
    return group, int(np.flatnonzero(group == gold).item())


class TrainingPairs:
    def __init__(self, retrieval, train, negatives, tokenizer, max_length):
        self.train = train
        self.negatives = negatives
        self.gold = retrieval.gold[train]
        self.queries = query_texts([retrieval.data.train[i] for i in train], "concat")
        self.products = [product_text(row, retrieval.stage1["product_fields"]) for row in retrieval.data.catalog]
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.query_lengths = text_lengths(tokenizer, self.queries)
        self.product_lengths = text_lengths(tokenizer, self.products)
        self.special = tokenizer.num_special_tokens_to_add(pair=True)

    def batch(self, indices, settings, epoch, seed, device, *, pad_to_limit=False):
        groups, labels = zip(*(sample_group(self.negatives[i], self.gold[i], self.train[i], epoch, seed, settings)
                               for i in indices))
        groups = np.stack(groups)
        clipped = self.query_lengths[indices, None] + self.product_lengths[groups] + self.special > self.max_length
        positives = int(clipped[np.arange(len(groups)), labels].sum())
        encoded = self.tokenizer(
            [self.queries[i] for i in indices for _ in range(groups.shape[1])],
            [self.products[i] for i in groups.ravel()], max_length=self.max_length,
            truncation="longest_first", padding="max_length" if pad_to_limit else True,
            return_tensors="pt").to(device)
        return encoded, torch.tensor(labels, dtype=torch.long, device=device), (positives, int(clipped.sum()) - positives)


def truncation_profile(tokenizer, queries, products, rows, gold, max_length):
    unique = np.unique(np.concatenate(rows))
    docs = text_lengths(tokenizer, [products[i] for i in unique])
    q_lengths = text_lengths(tokenizer, queries)
    special = tokenizer.num_special_tokens_to_add(pair=True)
    positives, negatives, clipped_positive, clipped_negative = 0, 0, 0, 0
    for query, candidates, target in zip(q_lengths, rows, gold, strict=True):
        clipped = query + docs[np.searchsorted(unique, candidates)] + special > max_length
        positive = candidates == target
        positives += int(positive.sum())
        negatives += len(candidates) - int(positive.sum())
        clipped_positive += int((clipped & positive).sum())
        clipped_negative += int((clipped & ~positive).sum())
    return {"positives": positives, "negatives": negatives, "clipped_positives": clipped_positive,
            "clipped_negatives": clipped_negative}


def update_batch(model, optimizer, scheduler, data, indices, settings, epoch, seed, device, *, diagnose=False,
                 pad_to_limit=False, observe=None):
    optimizer.zero_grad(set_to_none=True)
    totals = torch.zeros((), device=device)
    truncation = np.zeros(2, dtype=np.int64)
    k = settings["group_size"]
    group_loss = getattr(data, "group_loss", None)
    for start in range(0, len(indices), settings["microbatch_queries"]):
        part = indices[start:start + settings["microbatch_queries"]]
        padding = {"pad_to_limit": True} if pad_to_limit else {}
        encoded, labels, clipped = data.batch(part, settings, epoch, seed, device, **padding)
        if observe is not None:
            observe()
        with amp(device, settings["precision"]):
            logits = model(**encoded).logits
        if logits.shape != (len(part) * k, 1):
            raise ValueError("Expected one scalar logit per query-product pair")
        logits = logits.view(len(part), k).float()
        loss = (F.cross_entropy(logits, labels, reduction="sum") if group_loss is None
                else group_loss(logits, labels)) / len(indices)
        loss.backward()
        totals += loss.detach()
        truncation += clipped
    loss_value = float(totals)
    if not math.isfinite(loss_value):
        raise FloatingPointError("Training loss is nonfinite")
    norms = {}
    if diagnose:
        for name, module in (("encoder", model.base_model), ("head", model.classifier)):
            gradients = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
            norm = float(torch.stack(gradients).norm()) if gradients else 0.0
            if not 0 < norm < math.inf:
                raise FloatingPointError(f"Expected a finite, nonzero {name} gradient")
            norms[name] = norm
    optimizer.step()
    scheduler.step()
    return loss_value, truncation, norms


def optimization(model, settings, updates):
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    return optimizer, get_linear_schedule_with_warmup(optimizer, round(updates * settings["warmup_fraction"]), updates)


def probe_microbatch(model, pairs, settings, options, stress, representative, seed, device, limit):
    optimizer, scheduler = optimization(model, {**settings, "learning_rate": 0.0},
                                        1 + options["warmup_updates"] + options["timed_updates"])
    trial = {"microbatch_queries": settings["microbatch_queries"]}
    try:
        torch.cuda.reset_peak_memory_stats(device)
        # Allocate AdamW state before testing the longest padded microbatches.
        for batch in representative[:options["warmup_updates"]]:
            update_batch(model, optimizer, scheduler, pairs, batch, settings, 1, seed, device)
        update_batch(model, optimizer, scheduler, pairs, stress, settings, 1, seed, device, pad_to_limit=True)
        torch.cuda.synchronize(device)
        if torch.cuda.max_memory_reserved(device) <= limit:
            started = perf_counter()
            for batch in representative[options["warmup_updates"]:]:
                update_batch(model, optimizer, scheduler, pairs, batch, settings, 1, seed, device)
            torch.cuda.synchronize(device)
            count = sum(len(batch) for batch in representative[options["warmup_updates"]:])
            trial["pairs_per_second"] = count * settings["group_size"] / (perf_counter() - started)
        trial["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        trial["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        trial["fits"] = trial["peak_reserved_bytes"] <= limit
    except torch.cuda.OutOfMemoryError:
        trial.update(fits=False, oom=True)
    finally:
        del optimizer, scheduler
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    return trial


def calibrate_microbatch(model, pairs, settings, options, seed, device):
    """Measure training updates without using dev queries or changing the warm start."""
    if device.type != "cuda":
        raise ValueError("Automatic microbatch calibration requires CUDA")
    size = min(len(pairs.train), settings["effective_batch_queries"])
    rng = np.random.default_rng(seed)
    representative = [rng.choice(len(pairs.train), size=size, replace=False)
                      for _ in range(options["warmup_updates"] + options["timed_updates"])]
    stress = np.argsort(pairs.query_lengths, kind="stable")[-size:]
    candidates = [micro for micro in options["candidates"]
                  if micro <= size and settings["effective_batch_queries"] % micro == 0]
    if not candidates:
        raise ValueError("No automatic microbatch candidate divides the effective batch")
    available = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)
    limit = int(available * options["max_memory_fraction"])
    initial = {name: value.detach().to(device="cpu", copy=True) for name, value in model.state_dict().items()}
    random_state = capture_rng()
    trials = []
    model.train()
    try:
        for micro in candidates:
            restore_rng(random_state)
            trial = probe_microbatch(model, pairs, {**settings, "microbatch_queries": micro}, options,
                                     stress, representative, seed, device, limit)
            trials.append(trial)
            log("modernbert_microbatch_trial", memory_limit_bytes=limit, **trial)
    finally:
        model.load_state_dict(initial)
        restore_rng(random_state)
    eligible = [trial for trial in trials if trial["fits"] and "pairs_per_second" in trial]
    if not eligible:
        raise RuntimeError("No microbatch fit the calibration budget. Try gradient checkpointing or free GPU memory")
    winner = max(eligible, key=lambda trial: trial["pairs_per_second"])
    return {"microbatch_queries": winner["microbatch_queries"], "memory_limit_bytes": limit, "trials": trials}


def train_model(model, pairs, settings, seed, device, output, identity, resume):
    effective = settings["effective_batch_queries"]
    steps = math.ceil(len(pairs.train) / effective)
    optimizer, scheduler = optimization(model, settings, steps * settings["epochs"])
    last = output / "last.pt"
    epoch, cursor, steps_done, history = 1, 0, 0, []
    stats = {"positives": 0, "negatives": 0, "clipped_positives": 0, "clipped_negatives": 0, "seconds": 0.0}
    if resume and last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Training checkpoint belongs to a different run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        epoch, cursor, steps_done, history, stats = (saved[key] for key in
                                                    ("epoch", "cursor", "step", "history", "stats"))
        restore_rng(saved["rng"])
        del saved
    profile = getattr(pairs, "profile", None)
    label_counts = getattr(pairs, "label_counts", None)
    if profile is not None and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    while epoch <= settings["epochs"]:
        sampling_epoch = epoch + settings.get("sampling_epoch_offset", 0)
        order = np.random.default_rng(np.random.SeedSequence([seed, sampling_epoch])).permutation(len(pairs.train))
        while cursor < len(order):
            indices = order[cursor:cursor + effective]
            started = perf_counter()
            diagnose = steps_done % settings["log_every"] == 0
            loss, clipped, norms = update_batch(model, optimizer, scheduler, pairs, indices, settings, sampling_epoch,
                                                 seed, device, diagnose=diagnose,
                                                 observe=None if profile is None else
                                                 lambda: profile(stats.setdefault("input_profile", {})))
            stats["seconds"] += perf_counter() - started
            if label_counts is None:
                stats["positives"] += len(indices)
                stats["negatives"] += len(indices) * (settings["group_size"] - 1)
            else:
                for key, count in label_counts(indices, settings["group_size"]).items():
                    stats[key] = stats.get(key, 0) + count
            stats["clipped_positives"] += int(clipped[0])
            stats["clipped_negatives"] += int(clipped[1])
            steps_done += 1
            cursor += len(indices)
            if profile is not None and device.type == "cuda":
                for name, value in (("peak_allocated_bytes", torch.cuda.max_memory_allocated(device)),
                                    ("peak_reserved_bytes", torch.cuda.max_memory_reserved(device))):
                    stats[name] = max(stats.get(name, 0), value)
            if diagnose:
                log("modernbert_train", epoch=epoch, step=steps_done, loss=loss, gradient_norms=norms,
                    pairs_per_second=(stats["positives"] + stats["negatives"]
                                      + stats.get("unlabeled_pairs", 0)) / stats["seconds"])
            if steps_done % settings["checkpoint_every"] == 0 or cursor == len(order):
                save_checkpoint(last, {"identity": identity, "epoch": epoch, "cursor": cursor, "step": steps_done,
                                       "history": history, "stats": stats, "rng": capture_rng(),
                                       "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "scheduler": scheduler.state_dict()})
        weights = output / f"epoch_{epoch:02d}.pt"
        save_checkpoint(weights, {"identity": identity, "epoch": epoch, "model": model.state_dict()})
        history = [*history, {"epoch": epoch, "file": weights.name, "sha256": file_sha256(weights), **stats}]
        epoch, cursor = epoch + 1, 0
        stats = dict.fromkeys((key for key in stats if key != "input_profile"), 0)
    save_json(output / "summary.json", {"identity": identity, "epochs": history, "steps": steps_done})


class PairScorer:
    def __init__(self, model, tokenizer, queries, products, device, max_length, settings):
        self.model, self.tokenizer, self.device = model.eval(), tokenizer, device
        self.queries, self.products = queries, products
        self.max_length, self.settings = max_length, settings

    def score(self, queries, items):
        if not len(items):
            return np.empty(0, dtype=np.float32)
        with amp(self.device, self.settings["precision"]):
            return score_block(self.model, self.tokenizer, [self.queries[i] for i in queries],
                               [self.products[i] for i in items], self.max_length, self.settings["batch_size"],
                               self.device)

    def matrix(self, rows, path, identity):
        offsets = np.arange(len(rows) + 1) * rows.shape[1]
        return self._cached(rows.ravel(), offsets, rows.shape, path, identity)

    def ragged(self, rows, path, identity):
        offsets = np.r_[0, np.cumsum([len(row) for row in rows])]
        items = np.concatenate(rows)
        flat = self._cached(items, offsets, items.shape, path, identity)
        return np.split(flat, offsets[1:-1])

    def _cached(self, items, offsets, shape, path, identity):
        identity = score_cache_identity(items, offsets, shape, self.settings, identity)
        scores = np.full(shape, np.nan, dtype=np.float32)
        count = len(offsets) - 1
        done, seconds = 0, 0.0
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                scores, done, seconds = saved["scores"], int(saved["completed"]), float(saved["seconds"])
                if (saved["identity"].item() != identity or scores.shape != shape or scores.dtype != np.float32
                        or not 0 <= done <= count or not np.isfinite(scores.flat[:offsets[done]]).all()):
                    raise ValueError("Score matrix belongs to a different run")
        last = done
        flat = scores.reshape(-1)
        counts = np.diff(offsets)
        for start in range(done, count, self.settings["query_block"]):
            end = min(start + self.settings["query_block"], count)
            span = slice(offsets[start], offsets[end])
            started = perf_counter()
            flat[span] = self.score(np.repeat(np.arange(start, end), counts[start:end]), items[span])
            seconds += perf_counter() - started
            if end == count or end - last >= self.settings["save_every_queries"]:
                atomic_npz(path, identity=identity, scores=scores, completed=end, seconds=seconds)
                last = end
                log("modernbert_scoring", file=path.name, rows=end, total=count, seconds=seconds)
        return scores


class ScoreLookup:
    """Score only new query-item pairs when evaluating multiple candidate unions."""

    def __init__(self, scorer, rows, logits):
        self.scorer = scorer
        self.cache = [dict(zip(items, scores)) for items, scores in zip(rows, logits, strict=True)]

    def get(self, indices, rows):
        out = []
        for first in range(0, len(indices), self.scorer.settings["query_block"]):
            block = list(zip(indices[first:first + self.scorer.settings["query_block"]],
                             rows[first:first + self.scorer.settings["query_block"]], strict=True))
            missing = [(i, item) for i, items in block for item in items if item not in self.cache[i]]
            if missing:
                queries, items = zip(*missing)
                for (i, item), score in zip(missing, self.scorer.score(queries, items), strict=True):
                    self.cache[i][item] = score
            out.extend(np.asarray([self.cache[i][item] for item in items], dtype=np.float32) for i, items in block)
        return out
