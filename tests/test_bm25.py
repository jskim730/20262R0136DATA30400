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
from review_matching.bm25_experiment import recall_metrics, run_bm25, select_query_rows, validate_submission
from review_matching.bm25_tuning import BM25Tuning, load_search_config, result_order
from review_matching.bm25_interaction import term_weight


def catalog(texts):
    return [{"item_id": f"p{i}", "title": t, "store": "", "features": "", "description": ""}
            for i, t in enumerate(texts)]


class BM25Tests(unittest.TestCase):
    def test_normalized_tf_identity_and_short_document_effect(self):
        for k in (1.2,2.,4.,8.):
            for b in (0.,.5,.75,.9,1.):
                for tf,length in ((1,20),(1,173),(1,500),(5,173),(5,1000)):
                    expected=tf*(k+1)/(tf+k*(1-b+b*length/173.))
                    self.assertAlmostEqual(term_weight(tf,length,173.,k,b),expected,places=13)
            self.assertEqual(term_weight(1,173,173.,k,1.),1)
        # Even a single occurrence is amplified by larger k when its document is short.
        self.assertGreater(term_weight(1,20,173.,8.,1.),term_weight(1,20,173.,2.,1.))
        self.assertLess(term_weight(1,500,173.,8.,1.),term_weight(1,500,173.,2.,1.))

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
        # Check the actual scorer at the extended k1/b values, including empty documents.
        for k1, b in ((1.2, 1.), (2., .9), (4., 1.), (8., 0.), (8., .75), (8., .95), (8., 1.)):
            tuned = replace(config, k1=k1, b=b)
            expected = []
            for doc in documents:
                score = 0.
                for term, qtf in Counter(query.lower().split()).items():
                    tf = doc.count(term)
                    if tf:
                        df = sum(term in other for other in documents)
                        idf = math.log(1 + (len(documents) - df + .5) / (df + .5))
                        score += qtf * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avg_length))
                expected.append(score)
            np.testing.assert_allclose(BM25Index(catalog(texts), tuned).score(query)[0], expected,
                                       rtol=1e-13, atol=1e-13)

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

    def test_query_weighting_formulas_and_empty_reviews(self):
        rows = catalog(["red red box", "blue box", "wood table"])
        reviews = ["red red box", "red wood", "blue", "", "missing missing"]
        text = "\n\n".join(reviews)
        expected = {
            "binary": {"red": 1, "box": 1, "wood": 1, "blue": 1, "missing": 1},
            "log": {"red": 1 + math.log(3), "box": 1, "wood": 1, "blue": 1,
                    "missing": 1 + math.log(2)},
            "review_presence": {"red": 2, "box": 1, "wood": 1, "blue": 1, "missing": 1},
            "review_length_normalized": {"red": (2/3 + 1/2)/5, "box": 1/3/5,
                                         "wood": 1/2/5, "blue": 1/5, "missing": 1/5},
        }
        raw = BM25Index(rows, BM25Config())
        for mode, weights in expected.items():
            index = BM25Index(rows, BM25Config(query_weighting=mode))
            actual_weights, stats = index.query_weights(text, reviews)
            self.assertEqual(set(actual_weights), set(weights))
            for term in weights:
                self.assertAlmostEqual(actual_weights[term], weights[term])
            expected_scores = sum(weight * raw.score(term)[0] for term, weight in weights.items())
            np.testing.assert_allclose(index.score(text, reviews)[0], expected_scores, rtol=1e-13)
            self.assertEqual(stats, {"tokens": 8, "matched_tokens": 6})
            np.testing.assert_array_equal(index.score("", [""]*5)[0], [0,0,0])
        with self.assertRaises(ValueError):
            BM25Index(rows, BM25Config(query_weighting="review_presence")).score(text)
        with self.assertRaises(ValueError):
            BM25Config(query_weighting="unknown")

    def test_catalog_only_filter_recomputes_lengths_and_preserves_ids(self):
        rows = catalog(["common red1 red", "common blue", "common"])
        filtered = BM25Index(rows, BM25Config(high_df_threshold=.5))
        reference = BM25Index(catalog(["red1 red", "blue", ""]), BM25Config())
        np.testing.assert_array_equal(filtered.lengths, [2,1,0])
        self.assertEqual(filtered.excluded_terms, {"common"})
        self.assertEqual(filtered.item_ids, ["p0", "p1", "p2"])
        np.testing.assert_array_equal(filtered.score("common red1 red")[0], reference.score("red1 red")[0])
        np.testing.assert_array_equal(filtered.search("common", 3)[0], [0,1,2])
        # Even a number present in every document must survive the alphabetic filter.
        numeric = BM25Index(catalog(["common 123 red", "common 123 blue"]), BM25Config(high_df_threshold=.5))
        self.assertIn("123", numeric.postings)
        for value in (0, -1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                BM25Config(high_df_threshold=value)

    def test_subset_selection_is_strict_and_keeps_source_order(self):
        rows = [{"query_id": "q0"}, {"query_id": "q1"}, {"query_id": "q2"}]
        self.assertEqual(select_query_rows(rows, ["q2", "q0"]), [rows[0], rows[2]])
        for ids in ([], ["q0", "q0"], ["unknown"], [1]):
            with self.assertRaises(ValueError):
                select_query_rows(rows, ids)

    def test_selection_ties_do_not_depend_on_wall_time(self):
        first = {"metrics": {"recall@10": .2, "mrr@10": .1}, "key": "a", "seconds": 100}
        second = {"metrics": {"recall@10": .2, "mrr@10": .1}, "key": "b", "seconds": 1}
        self.assertLess(result_order(first), result_order(second))
        first["seconds"], second["seconds"] = 1, 100
        self.assertLess(result_order(first), result_order(second))

    def test_search_plan_validation(self):
        values = json.loads((Path(__file__).resolve().parents[1]/'configs/bm25_tuning_search.json').read_text())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'search.json'
            path.write_text(json.dumps(values))
            self.assertEqual(load_search_config(path), values)
            for changes in ({'screen_size':0}, {'query_weightings':['invalid']},
                            {'k1_values':[-1]}, {'b_values':[1.1]},
                            {'high_df_thresholds':[0]}, {'product_field_sets':{'../escape':['title']}}):
                path.write_text(json.dumps({**values, **changes}))
                with self.assertRaises(ValueError):
                    load_search_config(path)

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

    def test_tuning_subset_alignment_and_resume_reuses_completed_runs(self):
        products = catalog([f"word{i}" for i in range(12)])
        train = [{"query_id": f"q{i}", "item_id": f"p{i}",
                  "reviews": [{"text": f"word{i} word{i}"} for _ in range(5)]} for i in range(4)]
        data = {"catalog": products, "train_gold": train}
        with tempfile.TemporaryDirectory() as folder:
            with patch("review_matching.bm25_experiment.project_path", return_value=Path(folder)), \
                    patch("review_matching.bm25_tuning.project_path", return_value=Path(folder)), \
                    patch("review_matching.bm25_experiment.load_source", side_effect=lambda name: (data[name], "synthetic")), \
                    patch("review_matching.bm25_tuning.load_source", side_effect=lambda name: (data[name], "synthetic")):
                baseline = run_bm25(BM25Config(top_k=10,k1=2.0,b=1.0,query_weighting="log"),
                                    datasets=("train_gold",), limit=None, run_id="reference")
                with patch("review_matching.bm25_tuning.run_bm25", wraps=run_bm25) as called:
                    suite = BM25Tuning(baseline, "toy_suite", screen_size=2, workers=2)
                    suite.run(through="P1")
                    calls_after_first = called.call_count
                    self.assertGreaterEqual(calls_after_first, 4)
                    self.assertEqual(suite.state["phases"]["P1"]["winner"], "baseline")
                    self.assertEqual(len(suite.selected_ids), 2)
                    self.assertEqual(suite.selected, sorted(suite.selected))
                    for record in suite.state["runs"].values():
                        self.assertEqual(record["metrics"]["recall@10"], 1)
                        self.assertEqual(record["metrics"]["queries"], 2 if record["kind"] == "screen" else 4)
                        self.assertEqual(record["comparison_to_baseline"]["net_hits"], 0)
                    resumed = BM25Tuning(baseline, "toy_suite", screen_size=2, workers=2)
                    resumed.run(through="P1")
                    self.assertEqual(called.call_count, calls_after_first)
                    self.assertEqual(resumed.state["phases"], suite.state["phases"])
                    resumed.run(through="P5")
                    self.assertTrue({"P1","P2","P3","P4","P5","P5A"} <= set(resumed.state["phases"]))
                    self.assertEqual(resumed.state["current_winner"], "baseline")
                with self.assertRaises(ValueError):
                    BM25Tuning(baseline, "toy_suite", screen_size=3)
                record = next(r for r in suite.state["runs"].values() if r["kind"] == "screen")
                predictions = Path(folder) / record["run_id"] / "train_gold/top_scores.npy"
                original = predictions.read_bytes()
                predictions.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                with self.assertRaises(ValueError):
                    BM25Tuning(baseline, "toy_suite", screen_size=2)


if __name__ == "__main__":
    unittest.main()
