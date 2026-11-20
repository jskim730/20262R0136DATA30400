"""BM25 query-product graph features for the Contriever hybrid LambdaMART.

Each split gets its own graph: query nodes, product nodes, and one edge per
saved BM25 Top-K product. Edge values are normalised inside each query because
raw BM25 scores grow with query length. Features describe how strongly the
other queries in the same split claim a product (1 hop) and whether the
strongest competitor has a better product of its own (2 hops). No labels are
used to build the graph.
"""

import numpy as np


FEATURE_NAMES = (
    "graph_other_degree",       # log1p(other queries with the product in their Top-K)
    "graph_other_share_sum",    # log1p(sum of other queries' softmax shares)
    "graph_other_z_lse",        # log-sum-exp of other queries' z-scores
    "graph_competitor_share",   # strongest other query's share (0 without competitors)
    "graph_own_share",          # this query's share; NaN outside its Top-K
    "graph_own_z",              # this query's z-score; NaN outside its Top-K
    "graph_share_margin",       # own share minus competitor share
    "graph_reverse_rank",       # log rank of this query among the product's claimers
    "graph_reverse_fraction",   # (reverse rank - 1) / claimers
    "graph_competitor_favorite",  # competitor share / competitor's own top-1 share
    "graph_competitor_rank",    # log rank of the product in the competitor's list
    "graph_competitor_decisive",  # competitor's z gap between its rank 1 and rank 2
)


def edge_values(scores, temperature):
    """Return per-query z-scores and softmax shares over each saved Top-K row."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] < 2 or not np.isfinite(scores).all():
        raise ValueError("Expected finite [queries, K>=2] scores")
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    if np.any(np.diff(scores, axis=1) > 0):
        raise ValueError("Each query's scores must be sorted from rank 1")
    mean = scores.mean(axis=1, keepdims=True)
    spread = scores.std(axis=1, keepdims=True)
    z = np.divide(scores - mean, spread, out=np.zeros_like(scores), where=spread > 0)
    logits = z / temperature
    logits -= logits.max(axis=1, keepdims=True)
    share = np.exp(logits)
    share /= share.sum(axis=1, keepdims=True)
    return z, share


class BM25Graph:
    """Bipartite graph of one split's queries and their saved BM25 products."""

    def __init__(self, rows, scores, catalog_size, temperature):
        rows = np.asarray(rows)
        if rows.ndim != 2 or rows.shape != np.shape(scores) or not np.issubdtype(rows.dtype, np.integer):
            raise ValueError("Expected integer rows aligned with scores")
        if np.any((rows < 0) | (rows >= catalog_size)) or np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0):
            raise ValueError("Rows must be distinct catalog indices")
        self.rows = rows.astype(np.int64)
        self.queries, self.depth = rows.shape
        self.z, self.share = edge_values(scores, temperature)
        query = np.repeat(np.arange(self.queries), self.depth)
        product = self.rows.ravel()
        share, z = self.share.ravel(), self.z.ravel()
        self.degree = np.bincount(product, minlength=catalog_size)
        self.share_sum = np.bincount(product, weights=share, minlength=catalog_size)
        self.z_peak = np.full(catalog_size, -np.inf)
        np.maximum.at(self.z_peak, product, z)
        self.z_expsum = np.bincount(product, weights=np.exp(z - self.z_peak[product]), minlength=catalog_size)
        # Claimers of each product, strongest share first; ties by query order.
        order = np.lexsort((query, -share, product))
        starts = np.searchsorted(product[order], np.arange(catalog_size))
        position = np.empty(len(order), dtype=np.int64)
        position[order] = np.arange(len(order)) - starts[product[order]]
        self.reverse_rank = (position + 1).reshape(self.queries, self.depth)
        self.first = np.full(catalog_size, -1, dtype=np.int64)
        self.second = np.full(catalog_size, -1, dtype=np.int64)
        claimed = self.degree >= 1
        self.first[claimed] = order[starts[claimed]]
        shared = self.degree >= 2
        self.second[shared] = order[starts[shared] + 1]
        self.decisive = self.z[:, 0] - self.z[:, 1]

    def stats(self):
        touched = self.degree[self.degree > 0]
        return {"queries": int(self.queries), "depth": int(self.depth), "edges": int(self.rows.size),
                "products_touched": int(len(touched)),
                "degree_percentiles": {str(p): float(np.percentile(touched, p)) for p in (10, 50, 90, 99)},
                "max_degree": int(touched.max())}

    def features(self, query, ids):
        """Graph features for one query's candidates, excluding the query's own claim."""
        ids = np.asarray(ids, dtype=np.int64)
        own = self.rows[query]
        order = np.argsort(own)
        found = np.minimum(np.searchsorted(own[order], ids), self.depth - 1)
        present = own[order][found] == ids
        position = np.where(present, order[found], 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            own_share = np.where(present, self.share[query, position], np.nan)
            own_z = np.where(present, self.z[query, position], np.nan)
            other_degree = self.degree[ids] - present
            other_share_sum = np.maximum(self.share_sum[ids] - np.where(present, own_share, 0.0), 0.0)
            own_weight = np.where(present, np.exp(own_z - self.z_peak[ids]), 0.0)
            rest = self.z_expsum[ids] - own_weight
            other_lse = np.where(other_degree > 0, self.z_peak[ids] + np.log(np.maximum(rest, 1e-300)), np.nan)
            first = self.first[ids]
            competitor = np.where((first >= 0) & (first // self.depth == query), self.second[ids], first)
            has = competitor >= 0
            rival, rival_rank = np.divmod(np.where(has, competitor, 0), self.depth)
            competitor_share = np.where(has, self.share[rival, rival_rank], 0.0)
            reverse = np.where(present, self.reverse_rank[query, position], np.nan)
            columns = [
                np.log1p(other_degree), np.log1p(other_share_sum), other_lse, competitor_share,
                own_share, own_z, own_share - competitor_share, np.log(reverse),
                (reverse - 1) / np.maximum(self.degree[ids], 1),
                np.where(has, competitor_share / self.share[rival, 0], np.nan),
                np.where(has, np.log1p(rival_rank), np.nan),
                np.where(has, self.decisive[rival], np.nan),
            ]
        return np.column_stack(columns).astype(np.float32)
