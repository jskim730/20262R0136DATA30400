"""Review memory: deterministic TF-IDF neighbors and cost-only insertion on synthetic data."""

from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.review_memory import (fit_tfidf, insert_memory, load_memory_config, nearest_rows,
                                           review_bags)


def query(*texts):
    return {"reviews": [{"text": text} for text in texts]}


class ReviewMemoryTests(unittest.TestCase):
    def setUp(self):
        rows = [query("red kettle whistle", "kettle boils fast"),
                query("blue towel soft", "towel dries quick"),
                query("red kettle loud whistle", "fast kettle"),
                query("green towel soft", "towel quick"),
                query("plain words only", "unique zebra")]
        self.matrix, self.vocabulary = fit_tfidf(review_bags(rows, r"[a-z0-9]{2,}"), 2, 1.0)

    def test_tfidf_rows_are_unit_or_empty_and_filter_rare_words(self):
        norms = np.sqrt(np.asarray(self.matrix.multiply(self.matrix).sum(axis=1)).ravel())
        np.testing.assert_allclose(norms[:4], 1.0)
        self.assertEqual(norms[4], 0.0)  # only words seen once: no vocabulary terms remain
        self.assertEqual(self.vocabulary, 7)  # red kettle whistle fast towel soft quick (df >= 2)

    def test_nearest_rows_finds_same_product_and_respects_exclusion(self):
        memory = self.matrix[:2]
        similarity, rows = nearest_rows(self.matrix[2:4], memory, 1, 1)
        np.testing.assert_array_equal(rows[:, 0], [0, 1])
        self.assertTrue((similarity[:, 0] > 0).all())
        _, rows = nearest_rows(self.matrix[:4], self.matrix[:4], 1, 3, exclude=np.arange(4))
        np.testing.assert_array_equal(rows[:, 0], [2, 3, 0, 1])
        # Rows 0 and 2 share the same vector once df<2 words drop out: an exact tie, lower row first.
        top2_similarity, top2 = nearest_rows(self.matrix[2:3], self.matrix[:4], 2, 2)
        np.testing.assert_array_equal(top2[0], [0, 2])
        np.testing.assert_allclose(top2_similarity[0], [1.0, 1.0])
        top2_similarity, top2 = nearest_rows(self.matrix[1:2], self.matrix[:4], 2, 2, exclude=np.array([1]))
        np.testing.assert_array_equal(top2[0], [3, 0])  # self excluded; towel row before kettle row
        self.assertGreater(top2_similarity[0, 0], top2_similarity[0, 1])

    def test_ties_keep_lower_row_for_single_neighbor(self):
        memory = self.matrix[[0, 0]]
        _, rows = nearest_rows(self.matrix[[2]], memory, 1, 1)
        self.assertEqual(rows[0, 0], 0)

    def test_insert_replaces_only_last_ranks_and_skips_present_or_weak(self):
        top10 = np.arange(40).reshape(4, 10)
        candidates = np.array([[99], [15], [98], [97]])
        similarity = np.array([[.5], [.9], [.01], [.3]])
        ranked, modified = insert_memory(top10, candidates, similarity, 0.1)
        np.testing.assert_array_equal(modified, [True, False, False, True])
        np.testing.assert_array_equal(ranked[0], list(range(9)) + [99])
        np.testing.assert_array_equal(ranked[1], top10[1])  # candidate already in top-10
        np.testing.assert_array_equal(ranked[2], top10[2])  # below similarity gate
        np.testing.assert_array_equal(ranked[:, :9], top10[:, :9])

    def test_two_slots_fill_ranks_nine_and_ten_without_repeats(self):
        top10 = np.arange(10)[None]
        ranked, modified = insert_memory(top10, np.array([[50, 50]]), np.array([[.4, .3]]), 0.0)
        np.testing.assert_array_equal(ranked[0], list(range(9)) + [50])
        ranked, _ = insert_memory(top10, np.array([[50, 60]]), np.array([[.4, .3]]), 0.0)
        np.testing.assert_array_equal(ranked[0], list(range(8)) + [50, 60])
        self.assertTrue(modified[0])
        for row in ranked:
            self.assertEqual(len(set(row.tolist())), 10)

    def test_development_insertion_never_creates_hits(self):
        rng = np.random.default_rng(42)
        top10 = np.stack([rng.permutation(200)[:10] for _ in range(50)])
        gold = rng.integers(0, 200, 50)
        candidates = (gold + 1 + rng.integers(0, 198, 50)) % 200  # never the gold
        ranked, _ = insert_memory(top10, candidates[:, None], np.ones((50, 1)), 0.0)
        before = (top10 == gold[:, None]).any(1)
        after = (ranked == gold[:, None]).any(1)
        self.assertFalse((after & ~before).any())

    def test_config_validation(self):
        good = {"token_pattern": "[a-z]+", "min_df": 2, "max_df_fraction": .05, "chunk": 10,
                "slots": 1, "min_similarity": 0.0}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(good))
            self.assertEqual(load_memory_config(path), good)
            for key, value in (("slots", 11), ("min_df", 0), ("max_df_fraction", 0), ("extra", 1)):
                path.write_text(json.dumps({**good, key: value}))
                with self.assertRaises(ValueError):
                    load_memory_config(path)


if __name__ == "__main__":
    unittest.main()
