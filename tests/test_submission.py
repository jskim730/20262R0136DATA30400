"""Submission CSV: catalog positions map to IDs in query order."""

import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.common.submission import write_submission


class DenseSubmissionTests(unittest.TestCase):
    def test_submission_maps_catalog_positions_and_preserves_query_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "submission.csv"
            query_ids = ["q9", "q2"]
            catalog_ids = [f"p{i}" for i in range(12)]
            indices = np.array([list(range(9, -1, -1)), list(range(2, 12))], dtype=np.int32)
            validation = write_submission(path, query_ids, catalog_ids, indices)
            self.assertEqual(validation["rows"], 2)
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
            self.assertEqual(rows[1], ["q9"] + [f"p{i}" for i in range(9, -1, -1)])
            self.assertEqual(rows[2], ["q2"] + [f"p{i}" for i in range(2, 12)])
            with self.assertRaises(FileExistsError):
                write_submission(path, query_ids, catalog_ids, indices)
            with self.assertRaises(ValueError):
                write_submission(Path(directory) / "bad.csv", query_ids, catalog_ids, indices - 20)


if __name__ == "__main__":
    unittest.main()
