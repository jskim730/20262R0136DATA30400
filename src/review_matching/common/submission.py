"""Write and validate the ten-prediction Kaggle submission CSV."""

import csv
from pathlib import Path

import numpy as np


def validate_submission(path, query_ids, catalog_ids):
    expected_header = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
    allowed = set(catalog_ids)
    count = 0
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != expected_header:
            raise ValueError("Invalid submission header")
        for count, row in enumerate(reader, start=1):
            if count > len(query_ids) or len(row) != 11 or row[0] != query_ids[count - 1]:
                raise ValueError("Invalid submission row count, columns, or query order")
            if len(set(row[1:])) != 10 or not set(row[1:]) <= allowed:
                raise ValueError("Submission must contain 10 unique catalog IDs")
    if count != len(query_ids):
        raise ValueError("Missing submission queries")
    return {"rows": count, "columns": 11, "query_order_verified": True,
            "unique_catalog_ids_per_row": 10}


def write_submission(path, query_ids, catalog_ids, indices):
    if indices.shape != (len(query_ids), 10):
        raise ValueError("Expected ten predictions per query")
    if not np.issubdtype(indices.dtype, np.integer) or (indices < 0).any() or (indices >= len(catalog_ids)).any():
        raise ValueError("Predictions must be valid integer catalog positions")
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for query_id, row in zip(query_ids, indices):
            writer.writerow([query_id] + [catalog_ids[int(i)] for i in row])
    return validate_submission(path, query_ids, catalog_ids)
