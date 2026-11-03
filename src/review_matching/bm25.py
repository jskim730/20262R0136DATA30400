"""CPU BM25 over catalog metadata; no labels, neural models, or text logging."""

from array import array
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.2
    b: float = 0.75
    lowercase: bool = True
    token_pattern: str = r"\b\w+\b"
    product_fields: tuple = ("title", "store", "features", "description")
    review_separator: str = "\n\n"
    top_k: int = 100
    query_weighting: str = "raw"
    high_df_threshold: float | None = None

    def __post_init__(self):
        if not math.isfinite(self.k1) or self.k1 < 0:
            raise ValueError("k1 must be finite and nonnegative")
        if not math.isfinite(self.b) or not 0 <= self.b <= 1:
            raise ValueError("b must be in [0, 1]")
        if not isinstance(self.lowercase, bool):
            raise ValueError("lowercase must be boolean")
        pattern = re.compile(self.token_pattern)
        if pattern.groups or pattern.match("") is not None:
            raise ValueError("token_pattern must not capture groups or match empty text")
        allowed = {"title", "store", "features", "description"}
        if (not self.product_fields or set(self.product_fields) - allowed
                or len(set(self.product_fields)) != len(self.product_fields)):
            raise ValueError("Choose unique catalog text fields only")
        if not isinstance(self.review_separator, str) or not self.review_separator.isspace():
            raise ValueError("review_separator must be nonempty whitespace")
        if type(self.top_k) is not int or self.top_k < 10:
            raise ValueError("top_k must be an integer >= 10")
        if self.query_weighting not in {"raw", "binary", "log", "review_presence", "review_length_normalized"}:
            raise ValueError("Unsupported query_weighting")
        if self.high_df_threshold is not None and (
                not math.isfinite(self.high_df_threshold) or not 0 < self.high_df_threshold <= 1):
            raise ValueError("high_df_threshold must be in (0, 1]")

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if "product_fields" in values:
            values["product_fields"] = tuple(values["product_fields"])
        return cls(**values)

    def to_dict(self):
        return asdict(self)


def catalog_text(row, fields):
    # Field values only: do not inject field names, item IDs, or category labels.
    return "\n".join(row[field] for field in fields)


def review_query(row, separator):
    # All five original texts, in source order, with no truncation or selection.
    return separator.join(review["text"] for review in row["reviews"])


def deterministic_top_k(scores, k):
    """Descending score, then ascending original catalog position, even at cutoff."""
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected finite one-dimensional scores")
    if not 1 <= k <= len(scores):
        raise ValueError("k exceeds catalog size")
    threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
    above = np.flatnonzero(scores > threshold)
    tied = np.flatnonzero(scores == threshold)[:k - len(above)]
    chosen = np.concatenate((above, tied))
    return chosen[np.lexsort((chosen, -scores[chosen]))]


class BM25Index:
    def __init__(self, rows, config):
        if not rows:
            raise ValueError("Catalog must not be empty")
        self.config = config
        self.pattern = re.compile(config.token_pattern)
        self.excluded_terms = set()
        self.item_ids = [row["item_id"] for row in rows]
        if len(set(self.item_ids)) != len(self.item_ids):
            raise ValueError("Duplicate catalog IDs")
        self.lengths = np.zeros(len(rows), dtype=np.int64)
        postings = {}
        for position, row in enumerate(rows):
            counts = Counter(self.tokenize(catalog_text(row, config.product_fields)))
            self.lengths[position] = sum(counts.values())
            for term, count in counts.items():
                if term not in postings:
                    postings[term] = (array("i"), array("I"))
                postings[term][0].append(position)
                postings[term][1].append(count)
        if config.high_df_threshold is not None:
            self.excluded_terms = {term for term, (positions, _) in postings.items()
                                   if term.isalpha() and len(positions) / len(rows) >= config.high_df_threshold}
            for term in self.excluded_terms:
                positions, frequencies = postings.pop(term)
                self.lengths[np.asarray(positions, dtype=np.int32)] -= np.asarray(frequencies, dtype=np.int64)
        self.average_length = float(self.lengths.mean())
        if self.average_length == 0:
            raise ValueError("Catalog has no tokens")
        length_factor = config.k1 * (1 - config.b + config.b * self.lengths / self.average_length)
        self.postings = {}
        for term, (positions, frequencies) in postings.items():
            positions = np.asarray(positions, dtype=np.int32)
            tf = np.asarray(frequencies, dtype=np.float64)
            df = len(positions)
            # Positive IDF variant, as documented by Lucene BM25Similarity.
            idf = math.log1p((len(rows) - df + 0.5) / (df + 0.5))
            weights = idf * tf * (config.k1 + 1) / (tf + length_factor[positions])
            self.postings[term] = (positions, weights)

    def tokenize(self, text):
        tokens = self.pattern.findall(text.lower() if self.config.lowercase else text)
        return [t for t in tokens if t not in self.excluded_terms] if self.excluded_terms else tokens

    def query_weights(self, text, review_texts=None):
        counts = Counter(self.tokenize(text))
        mode = self.config.query_weighting
        if mode == "raw":
            weights = counts
        elif mode == "binary":
            weights = {term: 1 for term in counts}
        elif mode == "log":
            weights = {term: 1 + math.log(count) for term, count in counts.items()}
        else:
            if review_texts is None or len(review_texts) != 5:
                raise ValueError("This query_weighting requires five separate review texts")
            weights = Counter()
            for review in review_texts:
                tokens = self.tokenize(review)
                if mode == "review_presence":
                    weights.update(dict.fromkeys(tokens, 1))
                elif tokens:
                    for term, count in Counter(tokens).items():
                        # Each review contributes equal total mass; OOV tokens count in length.
                        weights[term] += count / len(tokens) / 5
        stats = {"tokens": sum(counts.values()),
                 "matched_tokens": sum(count for term, count in counts.items() if term in self.postings)}
        return weights, stats

    def score(self, text, review_texts=None):
        # [N_catalog] float64 on CPU. Repeated query terms contribute repeatedly.
        scores = np.zeros(len(self.item_ids), dtype=np.float64)
        query_weights, stats = self.query_weights(text, review_texts)
        for term, query_tf in query_weights.items():
            posting = self.postings.get(term)
            if posting is not None:
                positions, weights = posting
                # Each posting contains a document once; indexed += is valid here.
                scores[positions] += query_tf * weights
        return scores, stats

    def search(self, text, k, review_texts=None):
        scores, stats = self.score(text, review_texts)
        positions = deterministic_top_k(scores, k)
        return positions, scores[positions], stats

    def statistics(self):
        return {"documents": len(self.item_ids), "vocabulary_size": len(self.postings),
                "average_document_tokens": self.average_length,
                "min_document_tokens": int(self.lengths.min()),
                "max_document_tokens": int(self.lengths.max()),
                "empty_documents": int((self.lengths == 0).sum()),
                "posting_count": sum(len(p[0]) for p in self.postings.values()),
                "excluded_high_df_terms": len(self.excluded_terms)}
