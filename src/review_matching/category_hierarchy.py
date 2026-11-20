"""Shared taxonomy, hierarchical losses, metrics and training-state utilities."""

import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


METHODS = ("flat", "marginal", "conditional")


def validate_runtime_config(config):
    m, t = config["model"], config["training"]
    if (not m["model_id"] or not m["revision"] or m["pooling"] not in {"cls", "mean"}
            or type(m["max_length"]) is not int or m["max_length"] < 8 or m["max_length"] % 8
            or type(m["head_hidden_dim"]) is not int or m["head_hidden_dim"] < 1
            or not 0 <= m["head_dropout"] < 1):
        raise ValueError("Invalid backbone/input settings")
    for key in ("epochs", "microbatch", "effective_batch", "evaluation_batch", "cpu_threads", "log_every_updates", "checkpoint_every_updates"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (t["effective_batch"] % t["microbatch"]
            or any(not math.isfinite(t[k]) or t[k] <= 0 for k in ("backbone_learning_rate", "head_learning_rate"))
            or not 0 <= t["warmup_fraction"] < 1 or not math.isfinite(t["weight_decay"]) or t["weight_decay"] < 0):
        raise ValueError("Invalid batch or optimizer settings")
    if any(type(config["smoke"][k]) is not int or config["smoke"][k] < 1 for k in ("train", "valid", "epochs")):
        raise ValueError("Invalid smoke counts")
    if (any(not 0 < p <= 1 for p in config["evaluation"]["precision_targets"])
            or config["evaluation"]["minimum_validation_accepts"] < 1):
        raise ValueError("Invalid validation precision policy")



def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


class PathTaxonomy:
    def __init__(self, paths):
        self.paths = sorted(set(tuple(p) for p in paths))
        if not self.paths or any(len(p) != 4 or any(not isinstance(s, str) or not s for s in p) for p in self.paths):
            raise ValueError("Expected nonempty four-level full taxonomy paths")
        self.levels = [sorted({p[:d] for p in self.paths}) for d in range(1, 5)]
        self.lookups = [{p: i for i, p in enumerate(level)} for level in self.levels]
        self.sizes = [len(level) for level in self.levels]
        self.leaf_prefix = np.asarray([[self.lookups[d][p[:d + 1]] for d in range(4)] for p in self.paths])
        self.parents = []
        for d, level in enumerate(self.levels):
            self.parents.append(np.asarray([self.lookups[d - 1][p[:-1]] if d else 0 for p in level]))

    def leaf_ids(self, paths):
        return np.asarray([self.lookups[-1][tuple(s.strip() for s in p.split(" > "))] for p in paths], dtype=np.int64)


def stratified_split(labels, validation_count, seed):
    """Largest-remainder allocation, keeping each class in both partitions."""
    labels = np.asarray(labels, dtype=np.int64)
    classes, counts = np.unique(labels, return_counts=True)
    if (labels.ndim != 1 or len(classes) == 0 or counts.min() < 2
            or not len(classes) <= validation_count <= len(labels) - len(classes)):
        raise ValueError("Stratification requires at least one train and validation example per class")
    desired = counts * (validation_count / len(labels))
    allocated = np.clip(np.floor(desired).astype(int), 1, counts - 1)
    while allocated.sum() != validation_count:
        direction = 1 if allocated.sum() < validation_count else -1
        eligible = allocated < counts - 1 if direction == 1 else allocated > 1
        priority = desired - allocated if direction == 1 else allocated - desired
        chosen = int(np.argmax(np.where(eligible, priority, -np.inf)))
        allocated[chosen] += direction
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for label, nvalid in zip(classes, allocated):
        rows = rng.permutation(np.flatnonzero(labels == label))
        valid.extend(rows[:nvalid].tolist())
        train.extend(rows[nvalid:].tolist())
    return {"train": sorted(train), "valid": sorted(valid)}


def padded_groups(parent_ids, parent_count):
    groups = [np.flatnonzero(parent_ids == p) for p in range(parent_count)]
    if any(not len(g) for g in groups):
        raise ValueError("Taxonomy contains a childless group")
    indices = np.zeros((parent_count, max(map(len, groups))), dtype=np.int64)
    mask = np.zeros_like(indices, dtype=bool)
    slots = np.empty(len(parent_ids), dtype=np.int64)
    for parent, children in enumerate(groups):
        indices[parent, :len(children)] = children
        mask[parent, :len(children)] = True
        slots[children] = np.arange(len(children))
    return indices, mask, slots


class PathHead(nn.Module):
    def __init__(self, width, taxonomy, settings, method):
        super().__init__()
        if method not in METHODS:
            raise ValueError("Unknown category-path method")
        self.method = method
        self.sizes = taxonomy.sizes
        hidden = settings["head_hidden_dim"]
        self.trunk = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(settings["head_dropout"]))
        self.outputs = nn.ModuleList(nn.Linear(hidden, n) for n in (self.sizes if method == "conditional" else self.sizes[-1:]))
        self.register_buffer("leaf_prefix", torch.as_tensor(taxonomy.leaf_prefix, dtype=torch.long), persistent=False)
        for d in range(3):
            indices, mask, _ = padded_groups(taxonomy.leaf_prefix[:, d], taxonomy.sizes[d])
            self.register_buffer(f"descendants_{d}", torch.as_tensor(indices), persistent=False)
            self.register_buffer(f"descendants_mask_{d}", torch.as_tensor(mask), persistent=False)
        if method == "conditional":
            for d, parents in enumerate(taxonomy.parents):
                indices, mask, slots = padded_groups(parents, self.sizes[d - 1] if d else 1)
                for key, values in (("children", indices), ("child_mask", mask), ("parents", parents), ("slots", slots)):
                    self.register_buffer(f"{key}_{d}", torch.as_tensor(values), persistent=False)

    def forward(self, hidden):
        hidden = self.trunk(hidden)
        if self.method != "conditional":
            return self.outputs[0](hidden).float().log_softmax(1)
        joint = hidden.new_zeros((len(hidden), 1), dtype=torch.float32)
        for d, head in enumerate(self.outputs):
            logits = head(hidden).float()
            # [B,N] -> [B,parent_count,max_children], normalize siblings only.
            grouped = logits[:, getattr(self, f"children_{d}")]
            grouped = grouped.masked_fill(~getattr(self, f"child_mask_{d}"), -torch.inf)
            conditional = grouped.log_softmax(-1)[:, getattr(self, f"parents_{d}"), getattr(self, f"slots_{d}")]
            joint = joint[:, getattr(self, f"parents_{d}")] + conditional
        # [B,500] contains all joint path log probabilities; no greedy pruning.
        return joint

    def prefix_log_probs(self, log_probs, depth):
        grouped = log_probs[:, getattr(self, f"descendants_{depth}")]
        return grouped.masked_fill(~getattr(self, f"descendants_mask_{depth}"), -torch.inf).logsumexp(-1)

    def loss(self, log_probs, targets, spec):
        leaf = F.nll_loss(log_probs, targets)
        ancestor = leaf.new_zeros(())
        if self.method == "marginal":
            weights = spec["level_weights"]
            # Weighted MEAN over ancestor depths; lambda is independent of depth count.
            terms = [F.nll_loss(self.prefix_log_probs(log_probs, d), self.leaf_prefix[targets, d])
                     for d in range(3)]
            ancestor = sum(w * term for w, term in zip(weights, terms)) / sum(weights)
        return leaf + spec["ancestor_weight"] * ancestor, leaf, ancestor


def seed_runtime(seed, threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def resolve_dtype(device, requested):
    if device.type == "cpu":
        if requested not in {"auto", "float32"}:
            raise ValueError("CPU execution requires auto/float32 precision")
        return torch.float32
    if not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime")
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if requested == "auto":
        requested = "bfloat16" if native_bf16 else "float16"
    if requested == "bfloat16" and not native_bf16:
        raise ValueError("This GPU has no native BF16; use float16 or float32")
    if requested not in {"bfloat16", "float16", "float32"}:
        raise ValueError("Unknown precision")
    return getattr(torch, requested)


def classification_metrics(log_probs, labels, taxonomy, settings):
    labels = np.asarray(labels, dtype=np.int64)
    if log_probs.shape != (len(labels), taxonomy.sizes[-1]) or not torch.isfinite(log_probs).all():
        raise ValueError("Invalid validation probability/label shapes or values")
    ranked = log_probs.argsort(dim=1, descending=True, stable=True)[:, :min(3, log_probs.shape[1])].numpy()
    guesses = ranked[:, 0]
    hit = guesses == labels
    counts = np.bincount(labels, minlength=log_probs.shape[1])
    predicted = np.bincount(guesses, minlength=len(counts))
    tp = np.bincount(guesses[hit], minlength=len(counts))
    precision = np.divide(tp, predicted, out=np.zeros(len(counts), dtype=float), where=predicted > 0)
    recall = np.divide(tp, counts, out=np.zeros(len(counts), dtype=float), where=counts > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(counts), dtype=float), where=precision + recall > 0)
    conf = log_probs.max(1).values.exp().numpy()
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs(float(hit[bins == i].mean()) - float(conf[bins == i].mean())) * np.mean(bins == i)
              for i in range(10) if np.any(bins == i))
    policies = []
    order = np.argsort(-conf, kind="stable")
    ranked_conf = conf[order]
    ends = np.r_[ranked_conf[1:] != ranked_conf[:-1], True]
    sizes = np.arange(1, len(order) + 1)
    observed = np.cumsum(hit[order]) / sizes
    for target in settings["precision_targets"]:
        eligible = np.flatnonzero(ends & (sizes >= settings["minimum_validation_accepts"]) & (observed >= target))
        threshold = float(ranked_conf[eligible[-1]]) if len(eligible) else None
        keep = conf >= threshold if threshold is not None else np.zeros(len(conf), dtype=bool)
        policies.append({"target": target, "threshold": threshold, "accepted": int(keep.sum()),
                         "coverage": float(keep.mean()), "observed_precision": float(hit[keep].mean()) if keep.any() else None})
    metrics = {"examples": len(labels), "top1": float(hit.mean()), "top3": float((ranked == labels[:, None]).any(1).mean()),
               "macro_precision": float(precision.mean()), "macro_f1": float(f1.mean()),
               "macro_recall_present_classes": float(recall[counts > 0].mean()), "represented_classes": int((counts > 0).sum()),
               "prefix_top1": (taxonomy.leaf_prefix[guesses] == taxonomy.leaf_prefix[labels]).mean(0).tolist(),
               "nll": float(F.nll_loss(log_probs, torch.as_tensor(labels))), "ece_10_bins": float(ece),
               "precision_policies_fitted_on_validation": policies,
               "policy_scope": "Thresholds fitted and measured on this validation set; no independent precision guarantee."}
    per_class = [{"leaf_id": i, "support": int(counts[i]), "predicted": int(predicted[i]),
                  "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])} for i in range(len(counts))]
    return metrics, per_class


def optimizer_for(model, settings):
    groups = []
    for name, learning_rate in (("backbone", settings["backbone_learning_rate"]), ("category", settings["head_learning_rate"])):
        groups.append({"params": list(getattr(model, name).parameters()), "lr": learning_rate})
    return torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])


def scheduler_for(optimizer, updates, warmup_fraction):
    warmup = int(updates * warmup_fraction)
    def scale(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        return max(0., (updates - step) / max(1, updates - warmup))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def gradient_norm(model, prefix):
    norms = [p.grad.detach().float().norm().square() for n, p in model.named_parameters()
             if n.startswith(prefix) and p.grad is not None]
    return float(torch.stack(norms).sum().sqrt()) if norms else 0.


def checkpoint_training(path, model, optimizer, scheduler, scaler, state):
    # No in-memory copy of the best full model; only the active optimizer is saved.
    save_checkpoint(path, {**state, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng()})
