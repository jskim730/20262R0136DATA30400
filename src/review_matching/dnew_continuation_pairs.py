"""Group construction for the matched D_new continuation experiments."""

from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch
from torch.nn import functional as F

from .document_expansion_inputs import record_profile, review_bundles, stream, training_group


def remine(negatives, hard, query, epoch, seed, settings):
    """Swap the first bucket while keeping R1's other draws unless one collides."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, query]))
    first, last, count = settings["negative_buckets"][0]
    rows = negatives.copy()
    rows[first - 1:last] = hard
    used = set(rng.choice(hard, count, replace=False).tolist())
    for first, last, count in settings["negative_buckets"][1:]:
        pool = rows[first - 1:last]
        picks = rng.choice(len(pool), count, replace=False)
        collisions = [index for index in picks if pool[index] in used]
        if collisions:
            avoid = used.union(pool[picks].tolist())
            choices = [item for item in pool if item not in avoid]
            if len(choices) < len(collisions):
                raise ValueError("Too few unused negatives in the original RRF bucket")
            pool[collisions] = stream(seed, epoch, query, 72, first).choice(
                choices, len(collisions), replace=False)
        used.update(pool[picks].tolist())
    return rows


def split_slots(count, fraction, seed, epoch):
    return np.sort(stream(seed, epoch, 0, 71).choice(count, int(count * fraction), replace=False))


def inverse_candidates(rows, gold, catalog_size):
    """Index queries by candidate item, ordered by rank then query position."""
    positions = np.full(catalog_size, -1, dtype=np.int32)
    positions[gold] = np.arange(len(gold))
    ranks, queries = np.nonzero(positions[rows.T] >= 0)
    owners = positions[rows[queries, ranks]]
    order = np.argsort(owners, kind="stable")
    bounds = np.cumsum(np.bincount(owners, minlength=len(gold)))[:-1]
    return np.split(queries[order], bounds)


def column_groups(negatives, hard, train, gold, catalog_size, slots, width, seed, epoch):
    rrf_bank = inverse_candidates(negatives, gold, catalog_size)
    hard_bank = inverse_candidates(hard, gold, catalog_size)
    eligible = np.asarray([len(queries) >= width - 1 for queries in rrf_bank])
    if eligible.sum() < len(slots):
        raise ValueError("Too few training products with enough inverse RRF candidates")
    anchors = slots.copy()
    missing = ~eligible[anchors]
    eligible[anchors] = False
    anchors[missing] = stream(seed, epoch, 0, 73).choice(
        np.flatnonzero(eligible), int(missing.sum()), replace=False)
    confusers, rrf_counts = [], []
    for i in anchors:
        preferred = hard_bank[i]
        need = width - 1
        if len(preferred) > need:
            preferred = stream(seed, epoch, train[i], 74).choice(preferred, need, replace=False)
        used = set(preferred)
        fallback = list(islice((j for j in rrf_bank[i] if j not in used), need - len(preferred)))
        confusers.append(train[np.r_[preferred, np.asarray(fallback, dtype=np.intp)]])
        rrf_counts.append(len(fallback))
    return anchors, np.asarray(confusers), rrf_counts


def teacher_group(rows, selection_scores, target_scores, query, epoch, seed, buckets):
    rng = stream(seed, epoch, query, 75)
    top = np.argsort(-selection_scores, kind="stable")
    selected = [top[0]]
    for first, last, count in buckets:
        selected.extend(rng.choice(top[first - 1:last], size=count, replace=False))
    chosen = rng.permutation(selected)
    return rows[chosen], target_scores[chosen]


@dataclass
class Teacher:
    rows: np.ndarray
    selection_scores: np.ndarray
    target_scores: np.ndarray


@dataclass
class Targets:
    hard: torch.Tensor
    labels: torch.Tensor
    soft: torch.Tensor
    teacher: torch.Tensor


@dataclass
class Plan:
    active: np.ndarray
    mixed: dict
    columns: list | None
    details: dict


class ContinuationPairs:
    def __init__(self, retrieval, train_rows, negatives, encoder, ssl_encoder, probabilities, options,
                 hard, plan, teacher, *, pad_to_limit=False, reference_rows=None):
        self.train, self.train_rows, self.negatives = plan.active, train_rows, negatives
        self.gold = retrieval.gold[train_rows]
        self.catalog_ids = retrieval.data.catalog_ids
        self.bank = np.full(len(self.catalog_ids), -1, dtype=np.int32)
        # Matched arms attach only training-split reviews; the full-data arm also attaches dev reviews,
        # which is the same bank test scoring already uses.
        owners = retrieval.train if reference_rows is None else np.asarray(reference_rows)
        self.bank[retrieval.gold[owners]] = owners
        self.encoder, self.ssl_encoder = encoder, ssl_encoder
        self.probabilities, self.options, self.hard = probabilities, options, hard
        self.mixed, self.teacher, self.columns = plan.mixed, teacher, plan.columns
        self.pad_to_limit = pad_to_limit

    def row(self, pos, settings, epoch, seed):
        query, rows = int(self.train_rows[pos]), self.negatives[pos]
        # Dev rows come from a Top-200 snapshot with the own gold removed and -1 padding at the end.
        rows = rows[rows >= 0]
        if self.hard is not None:
            rows = remine(rows, self.hard[pos], query, epoch, seed, settings)
        items, target, chosen, refs, m = training_group(
            rows, self.gold[pos], query, epoch, seed, settings, self.bank, self.probabilities, True)
        specs = []
        for j, (item, ref) in enumerate(zip(items, refs, strict=True)):
            owner = int(self.bank[item]) if ref else -1
            if ref and (owner < 0 or (j == target and (owner != query or set(chosen).intersection(ref)))):
                raise ValueError("Training review ownership or disjointness check failed")
            specs.append((query, int(item), chosen, owner, ref))
        return specs, target, m

    def column(self, anchor, confusers, epoch, seed):
        query, item = int(self.train_rows[anchor]), int(self.gold[anchor])
        k = int(stream(seed, epoch, query, 2).choice((2, 3, 4, 5), p=self.probabilities))
        specs = [(int(q), item, tuple(stream(seed, epoch, q, 3).permutation(5)[:k]), -1, ())
                 for q in (query, *confusers)]
        order = stream(seed, epoch, query, 76).permutation(len(specs))
        return [specs[j] for j in order], int(np.flatnonzero(order == 0).item()), 0

    def ssl(self, query, epoch, seed):
        teacher = self.teacher
        items, targets = teacher_group(teacher.rows[query], teacher.selection_scores[query],
                                       teacher.target_scores[query], query, epoch, seed, self.options["ssl_buckets"])
        specs = []
        for item in items:
            owner = int(self.bank[item])
            refs = ()
            if owner >= 0:
                bundle = stream(seed, epoch, query, 77, item).integers(3)
                refs = review_bundles(self.catalog_ids[item], seed)[bundle]
            specs.append((query, int(item), tuple(range(5)), owner, refs))
        return specs, targets, sum(bool(spec[-1]) for spec in specs)

    def batch(self, indices, settings, epoch, seed, device, *, pad_to_limit=False):
        hard_specs, soft_specs, groups = [], [], []
        hard_rows, labels, soft_rows, soft_targets = [], [], [], []
        clipped = [0, 0]
        width = settings["group_size"]
        for i, pos in enumerate(self.train[indices]):
            if self.teacher is not None and pos in self.mixed:
                group, target, m = self.ssl(self.mixed[pos], epoch, seed)
                soft_rows.append(i)
                soft_targets.append(target)
                soft_specs.extend(group)
                kind = "ssl"
            else:
                if self.columns is not None and pos in self.mixed:
                    group, target, m = self.column(*self.columns[self.mixed[pos]], epoch, seed)
                    kind = "column"
                else:
                    group, target, m = self.row(pos, settings, epoch, seed)
                    kind = "row"
                hard_rows.append(i)
                labels.append(target)
                hard_specs.extend(group)
            groups.append((kind, len(group[0][2]), m))
        encoded = [None] * (width * len(indices))
        profiles = []
        for source, groups_at, pairs, targets in (
                (self.encoder, hard_rows, hard_specs, labels), (self.ssl_encoder, soft_rows, soft_specs, None)):
            if not pairs:
                continue
            for i, (tokens, segments) in enumerate(source.encode(pairs)):
                group, j = divmod(i, width)
                encoded[groups_at[group] * width + j] = tokens
                label = "unlabeled"
                if targets is not None:
                    gold = j == targets[group]
                    clipped[int(not gold)] += any(original > kept for original, kept, _ in segments)
                    label = "positive" if gold else "negative"
                profiles.append((label, len(pairs[i][-1]), segments))
        self.last_profiles, self.last_groups = profiles, groups
        pad_to_limit |= self.pad_to_limit
        batch = self.encoder.tokenizer.pad(encoded, padding="max_length" if pad_to_limit else True,
                                           max_length=self.encoder.length if pad_to_limit else None,
                                           return_tensors="pt").to(device)
        targets = Targets(*(torch.tensor(values, dtype=torch.long, device=device)
                            for values in (hard_rows, labels, soft_rows)),
                          torch.as_tensor(np.asarray(soft_targets, dtype=np.float32), device=device))
        return batch, targets, tuple(clipped)

    def group_loss(self, logits, targets):
        loss = F.cross_entropy(logits[targets.hard], targets.labels, reduction="sum")
        if len(targets.soft):
            log_p = F.log_softmax(targets.teacher, dim=1)
            log_q = F.log_softmax(logits[targets.soft] / self.options["temperature"], dim=1)
            loss = loss + self.options["ssl_weight"] * F.kl_div(log_q, log_p, reduction="sum", log_target=True)
        return loss

    def label_counts(self, indices, width):
        unlabeled = sum(pos in self.mixed for pos in self.train[indices]) if self.teacher is not None else 0
        labeled = len(indices) - unlabeled
        return {"positives": labeled, "negatives": labeled * (width - 1), "unlabeled_pairs": unlabeled * width}

    def profile(self, store):
        record_profile(store, self.last_profiles)
        for kind, k, m in self.last_groups:
            groups = store.setdefault("groups", {}).setdefault(kind, {})
            key = f"k{k}_m{m}"
            groups[key] = groups.get(key, 0) + 1
