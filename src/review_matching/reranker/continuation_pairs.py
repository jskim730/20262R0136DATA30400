"""Training groups for the R2 / R2_FULL continuation of D_new and the overlap-aware arms (A0-A3)."""

import numpy as np
import torch

from .expansion_inputs import record_profile, stream, training_group
from .overlap_loss import OverlapAuxiliary


def remine(negatives, hard, query, epoch, seed, settings):
    """Swap the first RRF bucket for hard negatives; keep the other draws unless one collides."""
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


class ContinuationPairs:
    """R2 groups: D_new's own top wrong answers replace the first RRF negative bucket."""

    def __init__(self, retrieval, train_rows, negatives, encoder, probabilities, hard, *,
                 pad_to_limit=False, reference_rows=None, active=None, bundles_for=None, overlap=None):
        self.train_rows, self.negatives, self.hard = train_rows, negatives, hard
        self.train = np.arange(len(train_rows)) if active is None else active
        self.gold = retrieval.gold[train_rows]
        self.bank = np.full(len(retrieval.data.catalog_ids), -1, dtype=np.int32)
        # R2 attaches only training-split reviews; R2_FULL also attaches dev reviews,
        # which is the same bank test scoring already uses.
        owners = retrieval.train if reference_rows is None else np.asarray(reference_rows)
        self.bank[retrieval.gold[owners]] = owners
        self.encoder, self.probabilities, self.pad_to_limit = encoder, probabilities, pad_to_limit
        # A1/A3: k = 5 groups attach one seeded test bundle to attachable negatives.
        self.bundles_for = bundles_for
        # A2/A3: Δ auxiliary loss ({"weight": λ, "top_negatives": n}); None keeps the R2 objective.
        self.auxiliary_loss = (OverlapAuxiliary(self, overlap["weight"], overlap["top_negatives"])
                               if overlap else None)
        self.last_specs = []

    def row(self, pos, settings, epoch, seed):
        query, rows = int(self.train_rows[pos]), self.negatives[pos]
        # Dev rows come from a Top-200 snapshot with the own gold removed and -1 padding at the end.
        rows = remine(rows[rows >= 0], self.hard[pos], query, epoch, seed, settings)
        items, target, chosen, refs, m = training_group(
            rows, self.gold[pos], query, epoch, seed, settings, self.bank, self.probabilities, True,
            self.bundles_for)
        specs = []
        for j, (item, ref) in enumerate(zip(items, refs, strict=True)):
            owner = int(self.bank[item]) if ref else -1
            if ref and (owner < 0 or (j == target and (owner != query or set(chosen).intersection(ref)))):
                raise ValueError("Training review ownership or disjointness check failed")
            specs.append((query, int(item), chosen, owner, ref))
        return specs, target, m

    def batch(self, indices, settings, epoch, seed, device, *, pad_to_limit=False):
        specs, labels, groups = [], [], []
        for pos in self.train[indices]:
            group, target, m = self.row(pos, settings, epoch, seed)
            specs.extend(group)
            labels.append(target)
            groups.append((len(group[0][2]), m))
        encoded, profiles, clipped = [], [], [0, 0]
        width = settings["group_size"]
        for i, (tokens, segments) in enumerate(self.encoder.encode(specs)):
            gold = i % width == labels[i // width]
            clipped[int(not gold)] += any(original > kept for original, kept, _ in segments)
            profiles.append(("positive" if gold else "negative", len(specs[i][-1]), segments))
            encoded.append(tokens)
        self.last_profiles, self.last_groups, self.last_specs = profiles, groups, specs
        pad_to_limit |= self.pad_to_limit
        batch = self.encoder.tokenizer.pad(encoded, padding="max_length" if pad_to_limit else True,
                                           max_length=self.encoder.length if pad_to_limit else None,
                                           return_tensors="pt").to(device)
        return batch, torch.tensor(labels, dtype=torch.long, device=device), tuple(clipped)

    def profile(self, store):
        record_profile(store, self.last_profiles, self.last_groups)
