"""Numeric review-pair plan shared by local preparation and GPU scoring."""

import numpy as np

from ..common.io import check_hashes, read_json


def read_plan(folder):
    receipt = read_json(folder / "plan.json")
    if receipt["schema"] != 1:
        raise ValueError("Unsupported query evaluation plan")
    check_hashes(folder, {"pairs.npz": receipt["pairs_sha256"]})
    with np.load(folder / "pairs.npz", allow_pickle=False) as saved:
        query, ref, offsets, order = (saved[name] for name in ("query_rows", "references", "offsets", "review_order"))
    count, fit = receipt["queries"], receipt["fit_queries"]
    if (any(a.dtype.kind not in "iu" for a in (query, ref, offsets, order))
            or query.shape != (count,) or ref.ndim != 1 or len(ref) != receipt["pairs"]
            or order.shape != (receipt["source_rows"], 5)
            or offsets.shape != (count + 1,) or offsets[0] != 0 or offsets[-1] != len(ref)
            or (np.diff(offsets) < 0).any() or len(np.unique(query)) != count or not 0 < fit < count
            or min(query.min(), ref.min()) < 0 or max(query.max(), ref.max()) >= len(order)
            or not np.all(np.sort(order, axis=1) == np.arange(5))):
        raise ValueError("Malformed query evaluation pairs or review indices")
    for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
        if np.any(np.diff(ref[start:stop]) <= 0):
            raise ValueError("Reference rows must be sorted and unique within each query")
    return receipt, query, ref, offsets, order
