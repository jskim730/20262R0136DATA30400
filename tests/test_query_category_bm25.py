"""Check query expansion against the unchanged BM25 scorer and exact rankings."""

from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.bm25 import BM25Config, BM25Index, deterministic_top_k
from review_matching.query_category_bm25 import append_path_scores, choose_recipe, gold_rank


class QueryCategoryBM25Tests(unittest.TestCase):
    def test_literal_append_matches_full_rescoring(self):
        catalog = [{"item_id": f"p{i}", "title": text, "features": "", "store": "", "description": ""}
                   for i, text in enumerate(("red red box", "blue chair", "box chair", "electronics blue"))]
        for mode in ("raw", "binary", "log"):
            index = BM25Index(catalog, BM25Config(query_weighting=mode))
            query, category = "red red box unknown", "box > electronics box"
            baseline = index.score(query)[0]
            counts = Counter(index.tokenize(query))
            actual = append_path_scores(index, baseline, counts, category)
            expected = index.score(query + "\n" + category)[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
            np.testing.assert_array_equal(baseline, index.score(query)[0])

    def test_exact_rank_agrees_with_deterministic_catalog_ties(self):
        scores = np.array([3., 1., 3., 0., 1.])
        order = deterministic_top_k(scores, len(scores))
        for gold in range(len(scores)):
            self.assertEqual(gold_rank(scores, gold), int(np.flatnonzero(order == gold)[0] + 1))

    def test_selection_cannot_see_evaluation_ranks(self):
        ranks = {"baseline": np.array([1, 20, 1, 1]), "expanded": np.array([1, 2, 50, 50])}
        self.assertEqual(choose_recipe(ranks, list(ranks), np.array([0, 1])), "expanded")
        ranks["expanded"][2:] = 1
        self.assertEqual(choose_recipe(ranks, list(ranks), np.array([0, 1])), "expanded")
        self.assertEqual(choose_recipe({"baseline": ranks["baseline"], "tie": ranks["baseline"]},
                                      ["baseline", "tie"], np.array([0, 1])), "baseline")


if __name__ == "__main__":
    unittest.main()
