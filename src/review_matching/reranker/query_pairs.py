"""Build disjoint same-product review pairs and mine negatives in a shared epoch bank."""

from itertools import combinations

import numpy as np
import torch

from ..postprocess.review_memory import review_bags, tfidf_rows, tfidf_vocabulary
from .expansion_inputs import allocate, stream


def review_split(rows, epoch, seed):
    choices = list(combinations(range(5), 2))
    orders = []
    for row in rows:
        rng = stream(seed, 0, row, 1)
        choice = choices[rng.permutation(len(choices))[(epoch - 1) % len(choices)]]
        other = [i for i in range(5) if i not in choice]
        orders.append([*rng.permutation(other), *rng.permutation(choice)])
    return np.asarray(orders, dtype=np.int8)


def mine_epoch(records, rows, order, seed, epoch, options, block):
    queries = [{"reviews": [r["reviews"][i] for i in o[:3]]} for r, o in zip(records, order, strict=True)]
    refs = [{"reviews": [r["reviews"][i] for i in o[3:]]} for r, o in zip(records, order, strict=True)]
    pattern = options["token_pattern"]
    bags = review_bags(refs, pattern)
    vocab, idf = tfidf_vocabulary(bags, options["min_df"], options["max_df_fraction"])
    bank = tfidf_rows(bags, vocab, idf).T.tocsc()
    probes = tfidf_rows(review_bags(queries, pattern), vocab, idf)
    categories = {}
    for i, r in enumerate(records):
        categories.setdefault(r["category_path"], []).append(i)
    fallback = 0
    groups = np.empty((len(rows), 8), dtype=np.int32)
    for start in range(0, len(rows), block):
        scores = (probes[start:start+block] @ bank).toarray()
        for i, values in enumerate(scores, start):
            values[i] = -np.inf
            # Stable ties matter since most sparse scores can be zero.
            cutoff = np.partition(values, -100)[-100]
            top = np.flatnonzero(values > cutoff)
            top = np.r_[top, np.flatnonzero(values == cutoff)[:100-len(top)]]
            ranked = top[np.lexsort((top, -values[top]))]
            rng = stream(seed, epoch, rows[i], 2)
            chosen = [i, *rng.choice(ranked[:10], 3, replace=False),
                      *rng.choice(ranked[10:], 2, replace=False)]
            same = [j for j in categories[records[i]["category_path"]] if j not in chosen]
            if not same:
                same = [j for j in ranked if j not in chosen]
                fallback += 1
                chosen.append(same[0])
            else:
                chosen.append(rng.choice(same))
            draw = rng.integers(len(rows))
            while draw in chosen:
                draw = rng.integers(len(rows))
            groups[i] = rng.permutation([*chosen, draw])
    return groups, fallback


class QueryPairs:
    def __init__(self, records, rows, order, groups, tokenizer, max_length, *, stress_padding=False):
        self.train, self.order, self.groups = rows[:groups.shape[1]], order, groups
        self.tokenizer, self.max_length = tokenizer, max_length
        self.stress_padding = stress_padding
        self.separator = tokenizer("\n\n", add_special_tokens=False)["input_ids"]
        probe = tokenizer("example", "other")
        ids, positions = probe["input_ids"], probe.sequence_ids()
        first = [j for j, value in enumerate(positions) if value == 0]
        second = [j for j, value in enumerate(positions) if value == 1]
        self.prefix, self.middle, self.suffix = ids[:first[0]], ids[first[-1]+1:second[0]], ids[second[-1]+1:]
        overhead = len(self.prefix) + len(self.middle) + len(self.suffix) + 3 * len(self.separator)
        self.review_budget = max_length - overhead
        if self.review_budget < 5:
            raise ValueError("Pair length is too small for the review inputs")
        # No individual review needs more than the whole pair budget, including during redistribution.
        self.tokens = []
        for start in range(0, len(rows), 128):
            texts = [review["text"] for record in records[start:start+128] for review in record["reviews"]]
            encoded = tokenizer(texts, add_special_tokens=False, truncation=True,
                                max_length=self.review_budget + 1)["input_ids"]
            self.tokens.extend(tuple(encoded[i:i+5]) for i in range(0, len(encoded), 5))

    def _segment(self, tokens, kept):
        ids = []
        for position, (review, count) in enumerate(zip(tokens, kept, strict=True)):
            if position:
                ids.extend(self.separator)
            ids.extend(review[:count])
        return ids

    def batch(self, indices, settings, epoch, seed, device, *, pad_to_limit=False):
        pad_to_limit = pad_to_limit or self.stress_padding
        order, groups = self.order[epoch-1], self.groups[epoch-1]
        features, labels, clipped = [], [], [0, 0]
        for i in indices:
            target = int(np.flatnonzero(groups[i] == i).item())
            labels.append(target)
            query = [self.tokens[i][j] for j in order[i, :3]]
            for col, ref in enumerate(groups[i]):
                tokens = query + [self.tokens[ref][j] for j in order[ref, 3:]]
                lengths = list(map(len, tokens))
                kept = allocate(lengths, self.review_budget)
                clipped[int(col != target)] += int(sum(lengths) > self.review_budget)
                ids = (self.prefix + self._segment(tokens[:3], kept[:3]) + self.middle
                       + self._segment(tokens[3:], kept[3:]) + self.suffix)
                features.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
        encoded = self.tokenizer.pad(features, padding="max_length" if pad_to_limit else True,
                                     max_length=self.max_length if pad_to_limit else None,
                                     return_tensors="pt").to(device)
        return encoded, torch.tensor(labels, dtype=torch.long, device=device), tuple(clipped)
