"""Top-10 helpers: validated selection of candidate columns and membership changes."""

import numpy as np

from .test_scores import gather


def membership(before, after, linked):
    removed = ~(before[:, :, None] == after[:, None, :]).any(2)
    added = ~(after[:, :, None] == before[:, None, :]).any(2)
    return {"changed_queries": int(removed.any(1).sum()),
            "removed_reference": int((removed & gather(linked, before)).sum()),
            "added_reference": int((added & gather(linked, after)).sum())}


def selected_items(items, columns):
    if (columns.shape != (len(items), 10) or (columns < 0).any() or (columns >= items.shape[1]).any()
            or (np.diff(np.sort(columns, axis=1), axis=1) == 0).any()):
        raise ValueError("Invalid or duplicate candidate columns")
    products = gather(items, columns)
    if (np.diff(np.sort(products, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate product IDs in a submission")
    return products
