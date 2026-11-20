"""Query-level comparisons for ModernBERT, rank fusion and LambdaMART."""

import numpy as np

from .contriever_hybrid_evaluation import score_features
from .contriever_hybrid_kaggle import popularity_counts
from .dense import rank_metrics
from .ltr_lambdamart import lambda_parameters
from .modernbert_candidates import rrf_scores


def rank_items(items, scores, k):
    # The original LTR ranks by descending score and then by ascending catalog row.
    return items[np.lexsort((items, -scores))[:k]]


def gold_ranks(rows, gold):
    miss = np.iinfo(np.int32).max
    return np.array([next((rank for rank, item in enumerate(items, 1) if item == target), miss)
                     for items, target in zip(rows, gold, strict=True)], dtype=np.int32)


def standardized(values):
    std = values.std()
    return (values - values.mean()) / std if std > 0 else np.zeros_like(values)


def order_fusion(items, logits, rrf, method, weight, constant):
    # Pool rows are in retriever order. Keep that order for tied scores.
    rrf_order = np.argsort(-rrf, kind="stable")
    ce_order = np.argsort(-logits, kind="stable")
    if method == "ce":
        return items[ce_order]
    original_rank = np.argsort(rrf_order) + 1
    ce_rank = np.argsort(ce_order) + 1
    if method == "linear":
        values = -((1 - weight) * original_rank + weight * ce_rank)
    elif method == "reciprocal":
        values = (1 - weight) / (constant + original_rank) + weight / (constant + ce_rank)
    elif method == "standardized":
        values = (1 - weight) * standardized(rrf) + weight * standardized(logits)
    else:
        raise ValueError(f"Unknown score fusion: {method}")
    return items[np.lexsort((original_rank, -values))]


def rrf_values(ranked, dense, lexical, fusion):
    return [rrf_scores(rows, d, b, fusion) for rows, d, b in zip(ranked, dense, lexical, strict=True)]


class Features:
    """Build the existing 16 features for either the original LTR union or given candidates."""

    def __init__(self, sources, catalog_size, reference_queries=None):
        self.sources = sources
        self.counts = popularity_counts(sources, catalog_size)
        n = len(sources[0][0])
        self.scale = (reference_queries - 1) / max(1, n - 1) if reference_queries is not None else 1.0

    def batch(self, indices, rows=None):
        pools = [None] * len(indices) if rows is None else rows
        items, features = zip(*(score_features(self.sources, i, self.counts, popularity_scale=self.scale,
                                              candidates=pool)
                                for i, pool in zip(indices, pools, strict=True)))
        return list(items), list(features)


def append_logits(features, logits):
    return [np.column_stack((x, s)).astype(np.float32, copy=False)
            for x, s in zip(features, logits, strict=True)]


def fit_ltr(rows, features, gold, indices, options, threads):
    import lightgbm as lgb

    matched = [(features[i], (rows[i] == gold[i]).astype(np.int8)) for i in indices if gold[i] in rows[i]]
    if not matched:
        raise ValueError("LambdaMART fit has no groups containing a gold item")
    groups, labels = zip(*matched)
    dataset = lgb.Dataset(np.concatenate(groups), label=np.concatenate(labels),
                          group=[len(x) for x in groups])
    return lgb.train(lambda_parameters({**options, "cpu_threads": threads}, options["seed"]),
                     dataset, num_boost_round=options["rounds"])


def predict_ltr(model, features, threads, batch=64):
    predictions = []
    for start in range(0, len(features), batch):
        group = features[start:start + batch]
        values = model.predict(np.concatenate(group), num_threads=threads)
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite LambdaMART prediction")
        predictions.extend(np.split(values, np.cumsum([len(x) for x in group])[:-1]))
    return predictions


def folds_for(indices, options):
    if len(indices) < options["folds"]:
        raise ValueError("Need at least one query per LambdaMART fold")
    order = np.random.default_rng(options["seed"]).permutation(indices)
    return [(np.setdiff1d(indices, fold), fold) for fold in np.array_split(order, options["folds"])]


def oof_ltr(rows, features, gold, options, threads, indices=None):
    indices = np.arange(len(rows)) if indices is None else indices
    predictions = {}
    for train, valid in folds_for(indices, options):
        model = fit_ltr(rows, features, gold, train, options, threads)
        predictions.update(zip(valid, predict_ltr(model, [features[i] for i in valid], threads), strict=True))
    return [predictions[i] for i in indices]


def ranked_ltr(rows, predictions, k=10):
    return [rank_items(items, scores, k) for items, scores in zip(rows, predictions, strict=True)]


def union_rows(rrf, ltr):
    return [np.concatenate((r, l[~np.isin(l, r)])) for r, l in zip(rrf, ltr, strict=True)]


def cv_union(base_rows, base_features, gold, rrf, feature_builder, lookup, options, threads):
    """Generate each outer fold's training union using only inner out-of-fold scores."""
    n = len(rrf)
    rows_by_query, rank_by_query = {}, {}
    k = rrf.shape[1]
    for train, valid in folds_for(np.arange(n), options):
        generator = fit_ltr(base_rows, base_features, gold, train, options, threads)
        valid_ltr = predict_ltr(generator, [base_features[i] for i in valid], threads)
        train_ltr = oof_ltr(base_rows, base_features, gold, options, threads, train)
        train_rows = union_rows(rrf[train], ranked_ltr([base_rows[i] for i in train], train_ltr, k))
        valid_rows = union_rows(rrf[valid], ranked_ltr([base_rows[i] for i in valid], valid_ltr, k))
        _, x_train = feature_builder.batch(train, train_rows)
        _, x_valid = feature_builder.batch(valid, valid_rows)
        x_train = append_logits(x_train, lookup.get(train, train_rows))
        x_valid = append_logits(x_valid, lookup.get(valid, valid_rows))
        model = fit_ltr(train_rows, x_train, gold[train], np.arange(len(train)), options, threads)
        ranks = gold_ranks(ranked_ltr(valid_rows, predict_ltr(model, x_valid, threads)), gold[valid])
        rows_by_query.update(zip(valid, valid_rows, strict=True))
        rank_by_query.update(zip(valid, ranks, strict=True))
    return [rows_by_query[i] for i in range(n)], np.asarray([rank_by_query[i] for i in range(n)])


def evaluate_grid(rows, logits, features, rrf, gold, epoch, scoring, options, threads, depth):
    """Compare scores using one immutable query cohort and aligned candidate order."""
    predictions = []
    for method in ("ce", "linear", "reciprocal", "standardized"):
        weights = [1.0] if method == "ce" else scoring["weights"]
        for weight in weights:
            ordered = [order_fusion(items, scores, prior, method, weight, scoring["rank_constant"])
                       for items, scores, prior in zip(rows, logits, rrf, strict=True)]
            predictions.append((method, weight, gold_ranks(ordered, gold)))
    for method, values in (("lambda_16", features), ("lambda_ce", append_logits(features, logits))):
        oof = oof_ltr(rows, values, gold, options, threads)
        predictions.append((method, None, gold_ranks(ranked_ltr(rows, oof), gold)))
    predictions.append(("rrf", 0.0, gold_ranks(rows, gold)))
    coverage = float(np.mean([target in row for target, row in zip(gold, rows, strict=True)]))
    return [{"epoch": epoch, "depth": depth, "method": method, "weight": weight,
             "candidate_recall": coverage, **rank_metrics(ranks, max_cutoff=10)}
            for method, weight, ranks in predictions]
