"""Score loading and sibling-review evidence features for the final fusion."""

import numpy as np

from ..common.io import read_json, resolve
from ..postprocess.column_norm import checked_file
from ..postprocess.overlap_evidence import candidate_evidence, median_years
from ..postprocess.review_memory import review_bags, tfidf_rows, tfidf_vocabulary
from .overlap_split import review_orders, take_reviews


def read_scores(path, cfg, data, kind, half, retrieval):
    folder = resolve(path)
    receipt, summary = (read_json(folder / name) for name in ("execution.json", "summary.json"))
    if (receipt["mode"] != "score" or receipt["kind"] != kind or receipt["half"] != half
            or receipt["source"] != data.source or receipt["retrieval"] != retrieval.identity
            or receipt["config_sha256"] != cfg["sha256"]):
        raise ValueError(f"Scoring receipt differs from the requested cohort: {folder}")
    with np.load(checked_file(folder, summary, "scores.npz"), allow_pickle=False) as saved:
        scores = {k: saved[k] for k in saved.files}
    if (not np.array_equal(scores["rows"], data.rows) or not np.array_equal(scores["query_rows"], data.indices)
            or scores["scores"].shape != data.rows.shape or scores["scores"].dtype != np.float32
            or not np.isfinite(scores["scores"]).all()):
        raise ValueError(f"Scores do not match the fixed candidate rows: {folder}")
    for name in ("extra", "full", "bare", "wrong"):
        q, c, v = (scores[f"{name}_{k}"] for k in ("query", "column", "scores"))
        if (q.shape != c.shape or q.shape != v.shape or not np.isfinite(v).all()
                or (q < 0).any() or (q >= len(data.rows)).any() or (c < 0).any()
                or (c >= data.rows.shape[1]).any() or len(np.unique(q*data.rows.shape[1]+c)) != len(q)
                or (kind == "train" and len(q))):
            raise ValueError("Invalid sparse scoring coordinates")
    if kind == "train":
        if receipt["attach"] or receipt["settings"]["precision"] != "float32" or summary["pairs"] != data.rows.size:
            raise ValueError("Invalid training score receipt")
        checked_file(folder, summary, "hard_negatives.npz")
    return scores, receipt, summary


def logits_for(scores, visible=None, variant="extra"):
    logit = scores["scores"].copy()
    if f"{variant}_query" in scores:
        q, c, values = (scores[f"{variant}_{k}"] for k in ("query", "column", "scores"))
        use = np.ones(len(q), bool) if visible is None else visible[scores["rows"][q, c]]
        logit[q[use], c[use]] = values[use]
    return logit


def rank(rows, scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(rows, order, axis=1), order


class Evidence:
    def __init__(self, references, queries, gold, idf_training_rows, options):
        pattern = options["token_pattern"]
        bags = review_bags(references, pattern)
        query_bags = review_bags(queries, pattern)
        fit_bags = [bags[i] for i in idf_training_rows]
        vocab, idf = tfidf_vocabulary(fit_bags, options["min_df"], options["max_df_fraction"])
        self.vocab_size = len(vocab)
        self.bank = tfidf_rows(bags, vocab, idf)
        self.queries = tfidf_rows(query_bags, vocab, idf)
        self.bank_dates, self.query_dates = median_years(references), median_years(queries)
        self.gold, self.chunk = gold, options["chunk"]

    def features(self, positions, rows, keep, catalog_size):
        bank = np.flatnonzero(keep)
        lookup = np.full(catalog_size, -1, dtype=np.int32)
        lookup[self.gold[bank]] = np.arange(len(bank))
        vectors = self.bank[bank].T.tocsc()
        reference = lookup[rows]
        features = np.zeros((*rows.shape, 3))
        features[..., 0] = reference >= 0
        for start in range(0, len(positions), self.chunk):
            sl = slice(start, start+self.chunk)
            p = positions[sl]
            scores = (self.queries[p] @ vectors).toarray()
            gaps = np.abs(self.query_dates[p, None] - self.bank_dates[bank][None, :])
            _, features[sl, :, 1], features[sl, :, 2] = candidate_evidence(scores, gaps, reference[sl])
        return features


def fusion_inputs(rows, logits, evidence, temperature, method):
    """Sort candidates by CE logit and build per-candidate fusion features.

    `ce_text_time_rrf` adds -log1p(original column). Stage 2 candidate rows are stored in descending
    RRF score (`stage2_candidates`), so the original column is the candidate's RRF position.
    """
    ranked, order = rank(rows, logits)
    values = np.take_along_axis(logits, order, axis=1).astype(np.float64) / temperature
    evidence = np.take_along_axis(evidence, order[..., None], axis=1)
    ranks = np.broadcast_to(-np.log(np.arange(1, rows.shape[1]+1)), rows.shape)
    features = np.concatenate((ranks[..., None], (values-values[:, :1])[..., None], evidence), axis=-1)
    if method == "ce_time":
        features = features[..., [0, 1, 2, 4]]
    elif method == "ce_text_time_rrf":
        features = np.concatenate((features, -np.log1p(order.astype(np.float64))[..., None]), axis=-1)
    return ranked, features


def logit_scale(logits, attachable, depth=30):
    """Mean per-query std of the top `depth` logits among candidates that never carry a reference.

    Training products and disclosed development products are attachable. They are excluded, so the
    sibling boosts of a reference-reading CE do not inflate its scale relative to epoch 2.
    """
    values = np.where(attachable, -np.inf, np.asarray(logits, dtype=np.float64))
    top = -np.sort(-values, axis=1)[:, :depth]
    valid = np.isfinite(top)
    counts = valid.sum(axis=1)
    use = counts >= 2
    if not use.any():
        raise ValueError("Need two unattachable candidates in some query to measure the logit scale")
    mean = np.where(valid, top, 0.0).sum(axis=1) / np.maximum(counts, 1)
    variance = (np.where(valid, top - mean[:, None], 0.0) ** 2).sum(axis=1) / np.maximum(counts, 1)
    return float(np.sqrt(variance[use]).mean())


def temperature_for(logits, reference, attachable):
    """Column-norm temperature: new logit scale over epoch 2's, on the same queries and unattachable candidates."""
    reference = np.asarray(reference, dtype=np.float64)
    if reference.shape != np.shape(logits) or not np.isfinite(reference).all():
        raise ValueError("Temperature needs aligned finite epoch 2 logits for the same candidates")
    scale, base = logit_scale(logits, attachable), logit_scale(reference, attachable)
    if not (np.isfinite(scale) and np.isfinite(base)) or min(scale, base) <= 0:
        raise ValueError("Need a finite positive fit logit scale")
    return scale / base


def dev_evidence(cfg, retrieval, data):
    """Evidence for dev probes: three probe reviews per query, the remaining reviews as references."""
    train = retrieval.data.train
    order = review_orders(len(train), cfg["probe"]["seed"])
    refs = [take_reviews(row, indices[3:]) for row, indices in zip(train, order, strict=True)]
    queries = [take_reviews(train[q], order[q, :3]) for q in data.indices]
    return Evidence(refs, queries, retrieval.gold, retrieval.train, cfg["tfidf"])


def join_probe_scores(fit_scores, confirm_scores, rows):
    joined = {"scores": np.concatenate((fit_scores["scores"], confirm_scores["scores"])), "rows": rows}
    for suffix in ("query", "column", "scores"):
        key = f"extra_{suffix}"
        tail = confirm_scores[key] + len(fit_scores["scores"]) if suffix == "query" else confirm_scores[key]
        joined[key] = np.concatenate((fit_scores[key], tail))
    return joined


def scenario(retrieval, data, evidence, positions, rate):
    keep = np.zeros(len(retrieval.gold), dtype=bool)
    keep[retrieval.train] = True
    if rate is not None:
        keep[data.indices[positions][data.present[str(rate)][positions]]] = True
    visible = np.zeros(len(retrieval.data.catalog), bool)
    visible[retrieval.gold[keep]] = True
    return visible, evidence.features(positions, data.rows[positions], keep, len(visible))
