"""Deterministic training groups and a shared token-budgeted ModernBERT pair encoder."""

from collections import Counter
from datetime import datetime, timezone
import hashlib

import numpy as np
import torch

from ..data.loading import product_text


def stream(seed, epoch, query, purpose, item=0):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, int(query), purpose, int(item)]))


def review_bundles(item_id, seed):
    key = hashlib.sha256(f"{seed}\0{item_id}".encode()).digest()
    a, b, c, d, e = np.random.default_rng(int.from_bytes(key[:16], "little")).permutation(5).tolist()
    return ((a, b), (c, d), (e, a))


def training_group(negatives, gold, query, epoch, seed, settings, bank, probabilities, attach, bundles_for=None):
    """One shuffled training group: (items, gold position, query review indices, references, attachable count).

    `bundles_for(item)` (overlap-aware arm A1): when the query keeps all five reviews (k = 5), each
    attachable negative carries one of its three seeded 2-review test bundles; the gold stays bare
    because its product has no other reviews. Without it, k = 5 groups have no attachments (R2).
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, int(query)]))
    sampled = [gold]
    # Same buckets, deep fallback and random draws as modernbert_training.sample_group.
    for first, last, count in settings["negative_buckets"]:
        pool = negatives[first - 1:last]
        if first > 100 and len(pool) < count:
            start, end = settings["deep_fallback"]
            pool = np.concatenate((pool, negatives[start - 1:end]))
        sampled.extend(rng.choice(pool, size=count, replace=False))
    rows = np.asarray(sampled, dtype=np.int32)
    if len(set(rows)) != settings["group_size"]:
        raise ValueError("The training group has repeated candidates")
    k = int(stream(seed, epoch, query, 2).choice((2, 3, 4, 5), p=probabilities))
    order = stream(seed, epoch, query, 3).permutation(5)
    eligible = bank[rows[1:]] >= 0
    references = [()] * len(rows)
    if attach and k < 5:
        donor = stream(seed, epoch, query, 1).integers(len(eligible))
        if eligible[donor]:
            references[0] = tuple(order[k:])
        for i, item in enumerate(rows[1:], 1):
            if eligible[i - 1]:
                references[i] = tuple(stream(seed, epoch, query, 4, item).permutation(5)[:5-k])
    elif attach and bundles_for is not None:
        for i, item in enumerate(rows[1:], 1):
            if eligible[i - 1]:
                bundles = bundles_for(int(item))
                references[i] = tuple(bundles[int(stream(seed, epoch, query, 5, item).integers(len(bundles)))])
    perm = rng.permutation(len(rows))
    return rows[perm], int(np.flatnonzero(perm == 0).item()), tuple(order[:k]), [
        references[i] for i in perm
    ], int(eligible.sum())


def review_month(review):
    timestamp = review.get("timestamp")
    if type(timestamp) is int:
        try:
            return datetime.fromtimestamp(timestamp / 1000, timezone.utc).strftime("%Y-%m")
        except (ValueError, OverflowError, OSError):
            pass
    return None


def allocate(lengths, budget):
    """Give each review an equal share, redistributing unused capacity."""
    limit = 0
    if lengths:
        low, high = 0, max(lengths)
        while low <= high:
            middle = (low + high) // 2
            if sum(min(n, middle) for n in lengths) <= budget:
                limit = middle
                low = middle + 1
            else:
                high = middle - 1
    kept = [min(n, limit) for n in lengths]
    spare = budget - sum(kept)
    for i, n in enumerate(lengths):
        if spare and n > kept[i]:
            kept[i] += 1
            spare -= 1
    return kept


class PairEncoder:
    """Specs hold query/item indices and a reference owner plus its review indices."""

    def __init__(self, tokenizer, queries, catalog, fields, reference_rows, length, review_limit, dates):
        self.tokenizer, self.length, self.review_limit, self.dates = tokenizer, length, review_limit, dates
        self.queries, self.catalog, self.fields, self.references = queries, catalog, fields, reference_rows
        self.review_tokens, self.products = ({}, {}), {}
        example = tokenizer("example", "other")
        ids = example["input_ids"]
        positions = example.sequence_ids()
        first = [i for i, value in enumerate(positions) if value == 0]
        second = [i for i, value in enumerate(positions) if value == 1]
        self.prefix, self.middle, self.suffix = ids[:first[0]], ids[first[-1]+1:second[0]], ids[second[-1]+1:]
        self.available = length - tokenizer.num_special_tokens_to_add(pair=True)
        if length < 32 or sum(map(len, (self.prefix, self.middle, self.suffix))) != length - self.available:
            raise ValueError("Unexpected ModernBERT pair template or token budget")
        self.header = tokenizer("\n\nReviews:\n", add_special_tokens=False)["input_ids"]
        self.separator = tokenizer("\n\n", add_special_tokens=False)["input_ids"]

    def cache(self, specs):
        needed = (set(), set())
        products = set()
        for query, item, query_indices, owner, indices in specs:
            needed[0].update((query, int(i)) for i in query_indices)
            needed[1].update((owner, int(i)) for i in indices)
            products.add(item)
        for source, wanted, cached in zip((self.queries, self.references), needed, self.review_tokens, strict=True):
            keys = sorted(wanted.difference(cached))
            if not keys:
                continue
            reviews = [source[q]["reviews"][i] for q, i in keys]
            months = [review_month(rv) if self.dates else None for rv in reviews]
            prefixes = [f"[{month}] " if month else "" for month in months]
            texts = [prefix + rv["text"] for prefix, rv in zip(prefixes, reviews, strict=True)]
            tokens = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
            cached.update(zip(keys, tokens, strict=True))
        keys = sorted(products.difference(self.products))
        if keys:
            tokens = self.tokenizer([product_text(self.catalog[item], self.fields) for item in keys],
                                    add_special_tokens=False)["input_ids"]
            self.products.update(zip(keys, tokens, strict=True))

    def review_segment(self, reviews, budget, limit, header=()):
        overhead = self.separator * max(0, len(reviews)-1)
        original = sum(map(len, reviews)) + len(header) + len(overhead)
        if not reviews:
            return [], (0, 0, 0)
        if len(header) + len(overhead) >= budget:
            return [], (original, 0, len(reviews))
        kept = allocate([min(len(ids), limit) for ids in reviews], budget-len(header)-len(overhead))
        result = list(header)
        for index, (ids, count) in enumerate(zip(reviews, kept, strict=True)):
            if index:
                result.extend(self.separator)
            result.extend(ids[:count])
        return result, (original, len(result), kept.count(0))

    def encode(self, specs):
        self.cache(specs)
        for query, item, q_indices, owner, refs in specs:
            q_tokens = [self.review_tokens[0][query, i] for i in q_indices]
            r_tokens = [self.review_tokens[1][owner, i] for i in refs]
            query_ids, q_profile = self.review_segment(q_tokens, self.available // 2, self.available)
            meta = self.products[item]
            meta_ids = meta[:self.available // 4]
            meta_profile = (len(meta), len(meta_ids), 0)
            ref_ids, r_profile = self.review_segment(r_tokens, self.available-len(query_ids)-len(meta_ids),
                                                      self.review_limit, self.header)
            ids = self.prefix + query_ids + self.middle + meta_ids + ref_ids + self.suffix
            yield {"input_ids": ids, "attention_mask": [1] * len(ids)}, (q_profile, meta_profile, r_profile)


def record_profile(store, profiles, groups=None):
    if groups is not None:
        groups_store = store.setdefault("groups_k_m", {})
        for k, m in groups:
            key = f"k{k}_m{m}"
            groups_store[key] = groups_store.get(key, 0) + 1
    by_pair = store.setdefault("pairs", {})
    for kind, attached, segments in profiles:
        key = f"{kind}_refs{attached}"
        pair = by_pair.setdefault(key, {"count": 0, "segments": {}, "original_length": {}, "retained_length": {}})
        pair["count"] += 1
        for name, (original, kept, dropped) in zip(("query", "metadata", "reference"), segments, strict=True):
            counts = pair["segments"].setdefault(name, [0, 0, 0, 0])
            counts[0] += original
            counts[1] += kept
            counts[2] += original > kept
            counts[3] += dropped
        for field, column in (("original_length", 0), ("retained_length", 1)):
            key = str(sum(segment[column] for segment in segments))
            histogram = pair[field]
            histogram[key] = histogram.get(key, 0) + 1


class ExpansionPairs:
    def __init__(self, retrieval, train, negatives, encoder, probabilities, attach):
        self.train, self.negatives, self.encoder = train, negatives, encoder
        self.gold = retrieval.gold[train]
        self.bank = np.full(len(retrieval.data.catalog), -1, dtype=np.int32)
        self.bank[retrieval.gold[retrieval.train]] = retrieval.train
        self.probabilities, self.attach = probabilities, attach
        encoder.cache([(int(q), int(g), range(5), -1, ()) for q, g in zip(train, self.gold, strict=True)])
        self.query_lengths = np.asarray([
            sum(len(encoder.review_tokens[0][int(q), j]) for j in range(5)) for q in train
        ])

    def batch(self, indices, settings, epoch, seed, device, *, pad_to_limit=False):
        specs, labels, groups = [], [], []
        for i in indices:
            query = int(self.train[i])
            items, target, chosen, refs, m = training_group(
                self.negatives[i], self.gold[i], query, epoch, seed, settings, self.bank,
                self.probabilities, self.attach)
            labels.append(target)
            groups.append((len(chosen), m))
            for j, (item, ref) in enumerate(zip(items, refs, strict=True)):
                owner = int(self.bank[item]) if ref else -1
                if ref and (owner < 0 or (j == target and (owner != query or set(chosen).intersection(ref)))):
                    raise ValueError("Training review ownership or disjointness check failed")
                specs.append((query, int(item), chosen, owner, ref))
        encoded, profiles, clipped = [], [], [0, 0]
        width = settings["group_size"]
        for i, (tokens, segments) in enumerate(self.encoder.encode(specs)):
            gold = i % width == labels[i // width]
            clipped[int(not gold)] += any(original > kept for original, kept, _ in segments)
            profiles.append(("positive" if gold else "negative", len(specs[i][-1]), segments))
            encoded.append(tokens)
        self.last_profiles, self.last_groups = profiles, groups
        batch = self.encoder.tokenizer.pad(encoded, padding="max_length" if pad_to_limit else True,
                                           max_length=self.encoder.length if pad_to_limit else None,
                                           return_tensors="pt").to(device)
        return batch, torch.tensor(labels, dtype=torch.long, device=device), tuple(clipped)

    def profile(self, store):
        record_profile(store, self.last_profiles, self.last_groups)


def audit_review_boundary(retrieval):
    def hashes(indices):
        return Counter(hashlib.sha256(rv["text"].encode()).digest()
                       for i in indices for rv in retrieval.data.train[i]["reviews"])
    train, dev = hashes(retrieval.train), hashes(retrieval.valid)
    shared = sum((train & dev).values())
    if shared:
        raise ValueError("An exact processed review body occurs in both training and development")
    missing = sum(review_month(rv) is None for i in retrieval.train for rv in retrieval.data.train[i]["reviews"])
    return {"shared_review_hashes": shared, "invalid_training_timestamps": int(missing)}
