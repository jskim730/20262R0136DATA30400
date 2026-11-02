"""Independent arithmetic and end-to-end checks with synthetic text only."""

from collections import Counter
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.bm25 import BM25Config, BM25Index, catalog_text, deterministic_top_k, review_query
from review_matching.bm25_experiment import recall_metrics, run_bm25, validate_submission


def catalog(texts):
    return [{"item_id": f"p{i}", "title": t, "store": "", "features": "", "description": ""}
            for i, t in enumerate(texts)]


class BM25Tests(unittest.TestCase):
    def test_scores_against_independent_scalar_formula(self):
        texts = ["red red box", "blue box", "red", "", "green table"]
        config = BM25Config()
        index = BM25Index(catalog(texts), config)
        query = "RED red box missing"
        actual, stats = index.score(query)
        documents = [text.split() for text in texts]
        avg_length = sum(map(len, documents)) / len(documents)
        expected = []
        for doc in documents:
            score = 0
            for term, qtf in Counter(query.lower().split()).items():
                tf = doc.count(term)
                if not tf:
                    continue
                df = sum(term in other for other in documents)
                idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
                score += qtf * idf * tf * (config.k1 + 1) / (tf + config.k1 * (1 - config.b + config.b * len(doc) / avg_length))
            expected.append(score)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
        self.assertEqual(stats, {"tokens": 4, "matched_tokens": 3})
        np.testing.assert_allclose(index.score("red red")[0], 2 * index.score("red")[0])
        positions, scores, _ = index.search(query, 3)
        np.testing.assert_array_equal(positions, np.argsort(-actual, kind="stable")[:3])
        self.assertEqual(scores.dtype, np.float64)

    def test_ties_and_no_matching_terms_are_deterministic(self):
        np.testing.assert_array_equal(deterministic_top_k(np.array([2., 1., 2., 2., 0.]), 2), [0, 2])
        np.testing.assert_array_equal(deterministic_top_k(np.zeros(20), 10), np.arange(10))
        index = BM25Index(catalog(["box", "table"]), BM25Config())
        for text in ("unseen", "", "!!!"):
            positions, scores, _ = index.search(text, 2)
            np.testing.assert_array_equal(positions, [0, 1])
            np.testing.assert_array_equal(scores, [0, 0])
        with self.assertRaises(ValueError):
            deterministic_top_k(np.array([float("nan")]), 1)

    def test_plain_inputs_and_config_validation(self):
        row = {"item_id": "secret_id", "category_path": "secret_category", "title": "Red",
               "store": "Store", "features": "Feature", "description": "Description"}
        config = BM25Config()
        self.assertEqual(catalog_text(row, config.product_fields), "Red\nStore\nFeature\nDescription")
        query = {"item_id": "secret_id", "category_path": "secret_category",
                 "reviews": [{"text": str(i), "rating": 5} for i in range(5)]}
        self.assertEqual(review_query(query, config.review_separator), "0\n\n1\n\n2\n\n3\n\n4")
        self.assertEqual(BM25Index(catalog(["X1 a_B"]), config).tokenize("X1 a_B!"), ["x1", "a_b"])
        for changes in ({"k1": -1}, {"k1": float("nan")}, {"b": 1.1}, {"top_k": 9},
                        {"product_fields": ("item_id",)}, {"token_pattern": "(a)"},
                        {"token_pattern": ".*"}, {"review_separator": ""}):
            with self.assertRaises(ValueError):
                replace(config, **changes)

    def test_metrics(self):
        predictions = np.tile(np.arange(12), (4, 1))
        metrics = recall_metrics(predictions, [0, 4, 9, 99])
        self.assertEqual(metrics["recall@1"], .25)
        self.assertEqual(metrics["recall@5"], .5)
        self.assertEqual(metrics["recall@10"], .75)
        self.assertAlmostEqual(metrics["mrr@10"], (1 + 1 / 5 + 1 / 10) / 4)

    def test_end_to_end_artifacts_and_collision(self):
        products = catalog([f"word{i}" for i in range(12)])
        train = [{"query_id": "q0", "item_id": "p3", "category_path": "unused",
                  "reviews": [{"text": "word3"} for _ in range(5)]}]
        test = [{"query_id": "t0", "reviews": [{"text": "word7"} for _ in range(5)]}]
        data = {"catalog": products, "train_gold": train, "test_queries": test}
        config = BM25Config(top_k=10)
        with tempfile.TemporaryDirectory() as folder:
            with patch("review_matching.bm25_experiment.project_path", return_value=Path(folder)), \
                    patch("review_matching.bm25_experiment.load_source", side_effect=lambda name: (data[name], "synthetic")):
                output = run_bm25(config, limit=None, run_id="full")
                report = json.loads((output / "summary.json").read_text())
                self.assertEqual(report["status"], "complete")
                self.assertEqual(report["datasets"]["train_gold"]["metrics"]["recall@10"], 1)
                self.assertEqual(report["index"]["documents"], 12)
                self.assertIsNone(report["datasets"]["test_queries"]["kaggle_score"])
                self.assertIn("bm25_submission.csv", report["artifact_sha256"])
                with (output / "bm25_submission.csv").open(newline="") as stream:
                    rows = list(csv.reader(stream))
                self.assertEqual(rows[1][:2], ["t0", "p7"])
                self.assertEqual(len(set(rows[1][1:])), 10)
                with self.assertRaises(FileExistsError):
                    run_bm25(config, limit=None, run_id="full")
                preview = run_bm25(config, datasets=("test_queries",), limit=1, run_id="smoke")
                self.assertTrue((preview / "test_top10_preview.csv").is_file())
                self.assertFalse((preview / "bm25_submission.csv").exists())
                rows[1][2] = rows[1][1]
                broken = Path(folder) / "broken.csv"
                with broken.open("w", newline="") as stream:
                    csv.writer(stream).writerows(rows)
                with self.assertRaises(ValueError):
                    validate_submission(broken, ["t0"], [p["item_id"] for p in products])


if __name__ == "__main__":
    unittest.main()
