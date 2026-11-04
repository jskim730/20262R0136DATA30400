"""Verify label-free retrieval parity and submission ID serialization."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.dense import METHODS, rank_batch, score_batch
from review_matching.dense_submission import retrieve_top10, selected_condition, write_submission


class DenseSubmissionTests(unittest.TestCase):
    def test_selection_metadata_supports_original_and_refined_runs(self):
        condition = {"metrics": {"queries": 20000, "recall@10": .47}}
        original = {"config": {"encoder_run": "vectors"},
                    "evaluations": {"full": {"queries": 20000, "methods": {"top2": condition}}}}
        config, actual = selected_condition(Path("unused"), original, "top2")
        self.assertEqual(config["encoder_run"], "vectors")
        self.assertEqual(actual, condition)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "config.json").write_text(json.dumps({"retrieval_config": {"encoder_run": "vectors"}}))
            refined = {"config": {"review_counts": [3, 4]}, "evaluations": {"full": {"top3": condition}}}
            config, actual = selected_condition(folder, refined, "top3")
            self.assertEqual(config["encoder_run"], "vectors")
            self.assertEqual(actual["metrics"]["queries"], 20000)
            with self.assertRaises(ValueError):
                selected_condition(folder, refined, "top4")

    def test_label_free_retrieval_matches_evaluation_for_each_method(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(82)
        products = rng.normal(size=(23, 8)).astype(np.float32)
        reviews = rng.normal(size=(3, 5, 8)).astype(np.float32)
        for a in (products, reviews):
            a /= np.linalg.norm(a, axis=-1, keepdims=True)
        queries = reviews.mean(axis=1)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        scores, individual, _ = score_batch(torch.from_numpy(products), torch.from_numpy(reviews), torch.from_numpy(queries))
        for method in METHODS + ("top3", "top4"):
            actual, values = retrieve_top10(products, reviews, queries,
                {"method": method, "batch_size": 2, "progress_every": 100}, "synthetic")
            if method in scores:
                expected_scores = scores[method].numpy()
            else:
                expected_scores = np.sort(individual.numpy(), axis=1)[:, -int(method[-1]):].mean(axis=1)
            expected, expected_values, _ = rank_batch(expected_scores, [0, 1, 2], 10)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_allclose(values, expected_values, rtol=0, atol=2e-7)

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
