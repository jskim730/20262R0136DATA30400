"""Category taxonomy paths and the stratified train/dev split of labelled queries."""

import numpy as np


class PathTaxonomy:
    def __init__(self, paths):
        self.paths = sorted(set(tuple(p) for p in paths))
        if not self.paths or any(len(p) != 4 or any(not isinstance(s, str) or not s for s in p) for p in self.paths):
            raise ValueError("Expected nonempty four-level full taxonomy paths")
        self.levels = [sorted({p[:d] for p in self.paths}) for d in range(1, 5)]
        self.lookups = [{p: i for i, p in enumerate(level)} for level in self.levels]
        self.sizes = [len(level) for level in self.levels]
        self.leaf_prefix = np.asarray([[self.lookups[d][p[:d + 1]] for d in range(4)] for p in self.paths])
        self.parents = []
        for d, level in enumerate(self.levels):
            self.parents.append(np.asarray([self.lookups[d - 1][p[:-1]] if d else 0 for p in level]))

    def leaf_ids(self, paths):
        return np.asarray([self.lookups[-1][tuple(s.strip() for s in p.split(" > "))] for p in paths], dtype=np.int64)


def stratified_split(labels, validation_count, seed):
    """Largest-remainder allocation, keeping each class in both partitions."""
    labels = np.asarray(labels, dtype=np.int64)
    classes, counts = np.unique(labels, return_counts=True)
    if (labels.ndim != 1 or len(classes) == 0 or counts.min() < 2
            or not len(classes) <= validation_count <= len(labels) - len(classes)):
        raise ValueError("Stratification requires at least one train and validation example per class")
    desired = counts * (validation_count / len(labels))
    allocated = np.clip(np.floor(desired).astype(int), 1, counts - 1)
    while allocated.sum() != validation_count:
        direction = 1 if allocated.sum() < validation_count else -1
        eligible = allocated < counts - 1 if direction == 1 else allocated > 1
        priority = desired - allocated if direction == 1 else allocated - desired
        chosen = int(np.argmax(np.where(eligible, priority, -np.inf)))
        allocated[chosen] += direction
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for label, nvalid in zip(classes, allocated):
        rows = rng.permutation(np.flatnonzero(labels == label))
        valid.extend(rows[:nvalid].tolist())
        train.extend(rows[nvalid:].tolist())
    return {"train": sorted(train), "valid": sorted(valid)}
