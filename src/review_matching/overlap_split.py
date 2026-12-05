"""Fixed probe/reference review split shared by the GPU scoring and CPU fusion steps.

The ModernBERT overlap simulation scores probes on GPU (`score-overlap-probes`) and adds review
evidence on CPU (`modernbert_overlap_fusion.py`). Both derive each product's split from here.
"""

import numpy as np


def review_orders(count, seed):
    """One fixed permutation of each labeled product's five reviews."""
    rng = np.random.default_rng([seed, 2])
    return np.stack([rng.permutation(5) for _ in range(count)])


def take_reviews(row, indices):
    if len(row["reviews"]) != 5:
        raise ValueError("Expected exactly five reviews per training query")
    return {"reviews": [row["reviews"][j] for j in indices]}
