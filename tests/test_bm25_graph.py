"""BM25 query-product graph features on a hand-checkable synthetic graph."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.bm25_graph import FEATURE_NAMES, BM25Graph, edge_values


ROWS = np.array([[0, 1, 2], [1, 3, 0], [4, 1, 5]])
SCORES = np.array([[3.0, 2.0, 1.0], [5.0, 4.0, 1.0], [2.0, 1.5, 0.0]])
COLUMN = {name: i for i, name in enumerate(FEATURE_NAMES)}


class BM25GraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = BM25Graph(ROWS, SCORES, catalog_size=7, temperature=1.0)
        self.z, self.share = edge_values(SCORES, 1.0)

    def test_edge_values_are_normalised_inside_each_query(self):
        np.testing.assert_allclose(self.share.sum(axis=1), 1.0)
        np.testing.assert_allclose(self.z.mean(axis=1), 0.0, atol=1e-12)
        # Scaling a query's raw scores must not change its edges.
        z, share = edge_values(SCORES * 10.0, 1.0)
        np.testing.assert_allclose(share, self.share)
        np.testing.assert_allclose(z, self.z)

    def test_own_claim_is_excluded_and_strongest_rival_is_used(self):
        row = self.graph.features(0, np.array([1]))[0]
        self.assertAlmostEqual(row[COLUMN["graph_other_degree"]], np.log1p(2), places=6)
        rival = max(self.share[1, 0], self.share[2, 1])
        self.assertAlmostEqual(row[COLUMN["graph_competitor_share"]], rival, places=6)
        self.assertAlmostEqual(row[COLUMN["graph_own_share"]], self.share[0, 1], places=6)
        self.assertAlmostEqual(row[COLUMN["graph_share_margin"]], self.share[0, 1] - rival, places=6)
        expected_lse = np.log(np.exp(self.z[1, 0]) + np.exp(self.z[2, 1]))
        self.assertAlmostEqual(row[COLUMN["graph_other_z_lse"]], expected_lse, places=5)
        others = sorted([self.share[0, 1], self.share[1, 0], self.share[2, 1]], reverse=True)
        self.assertAlmostEqual(row[COLUMN["graph_reverse_rank"]], np.log(others.index(self.share[0, 1]) + 1), places=6)

    def test_competitor_two_hop_values(self):
        row = self.graph.features(0, np.array([1]))[0]
        winner = 1 if self.share[1, 0] >= self.share[2, 1] else 2
        rank = 0 if winner == 1 else 1
        self.assertAlmostEqual(row[COLUMN["graph_competitor_rank"]], np.log1p(rank), places=6)
        self.assertAlmostEqual(row[COLUMN["graph_competitor_favorite"]],
                               self.share[winner, rank] / self.share[winner, 0], places=6)
        self.assertAlmostEqual(row[COLUMN["graph_competitor_decisive"]],
                               self.z[winner, 0] - self.z[winner, 1], places=6)

    def test_products_outside_own_list_and_unclaimed_products(self):
        absent, solo, unclaimed = self.graph.features(0, np.array([5, 2, 6]))
        self.assertTrue(np.isnan(absent[COLUMN["graph_own_share"]]))
        self.assertTrue(np.isnan(absent[COLUMN["graph_reverse_rank"]]))
        self.assertAlmostEqual(absent[COLUMN["graph_other_degree"]], np.log1p(1), places=6)
        self.assertAlmostEqual(absent[COLUMN["graph_competitor_share"]], self.share[2, 2], places=6)
        # Product 2 is claimed only by query 0 itself: no competition remains.
        self.assertEqual(solo[COLUMN["graph_other_degree"]], 0)
        self.assertEqual(solo[COLUMN["graph_competitor_share"]], 0)
        self.assertTrue(np.isnan(solo[COLUMN["graph_other_z_lse"]]))
        self.assertTrue(np.isnan(solo[COLUMN["graph_competitor_favorite"]]))
        self.assertEqual(unclaimed[COLUMN["graph_other_degree"]], 0)
        self.assertTrue(np.isnan(unclaimed[COLUMN["graph_competitor_rank"]]))

    def test_rejects_unsorted_or_duplicate_rows(self):
        with self.assertRaises(ValueError):
            BM25Graph(ROWS, SCORES[:, ::-1], 7, 1.0)
        with self.assertRaises(ValueError):
            BM25Graph(np.array([[0, 0, 1]]), np.array([[3.0, 2.0, 1.0]]), 7, 1.0)


class ObjectiveTests(unittest.TestCase):
    def test_binary_parameters_keep_trees_and_drop_ranking_keys(self):
        from review_matching.bm25_graph_ltr import binary_parameters
        from review_matching.ltr_lambdamart import lambda_parameters
        options = {"truncation_level": 105, "learning_rate": .05, "num_leaves": 15, "min_data_in_leaf": 100,
                   "lambda_l2": 0, "max_bin": 255, "feature_fraction": 1, "cpu_threads": 1}
        ranking = lambda_parameters(options, 42)
        binary = binary_parameters(ranking)
        self.assertEqual(binary["objective"], "binary")
        self.assertNotIn("label_gain", binary)
        self.assertNotIn("lambdarank_truncation_level", binary)
        self.assertEqual({k: v for k, v in ranking.items() if k in binary and k != "objective"},
                         {k: v for k, v in binary.items() if k != "objective"})

    def test_paired_delta_counts_hits_on_both_sides(self):
        from review_matching.bm25_graph_ltr import paired
        result = paired(np.array([1, 50, 300, 5]), np.array([20, 3, 300, 5]), 10, 0, 200)
        self.assertEqual((result["new_hits"], result["new_misses"], result["delta"]), (1, 1, 0.0))


if __name__ == "__main__":
    unittest.main()
