"""Independent scalar arithmetic, ties and ranking diagnostics for exact retrieval."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.dense import (METHODS, exact_gold_ranks, medoid_indices, paired_comparison,
                                 rank_batch, rank_metrics, score_batch, validate_vectors)
from review_matching.dense_experiment import verify_predictions


class DenseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(42)
        self.products = rng.normal(size=(37, 8)).astype(np.float32)
        self.reviews = rng.normal(size=(3, 5, 8)).astype(np.float32)
        for a in (self.products, self.reviews):
            a /= np.linalg.norm(a, axis=-1, keepdims=True)
        self.queries = self.reviews.mean(axis=1)
        self.queries /= np.linalg.norm(self.queries, axis=-1, keepdims=True)

    def score(self, reviews=None, queries=None):
        return score_batch(torch.from_numpy(self.products), torch.from_numpy(self.reviews if reviews is None else reviews),
                           torch.from_numpy(self.queries if queries is None else queries))

    def test_all_methods_against_scalar_dot_products(self):
        scores, individual, selected = self.score()
        for b in range(len(self.reviews)):
            medoid_scores = [sum(math.fsum(float(x) * float(y) for x, y in zip(r, other))
                                 for j, other in enumerate(self.reviews[b]) if j != i)
                             for i, r in enumerate(self.reviews[b])]
            chosen = max(range(5), key=lambda j: medoid_scores[j])
            self.assertEqual(int(selected[b]), chosen)
            for c, p in enumerate(self.products):
                single = [math.fsum(float(x) * float(y) for x, y in zip(r, p)) for r in self.reviews[b]]
                expected = {"mean": math.fsum(float(x) * float(y) for x, y in zip(self.queries[b], p)),
                            "max": max(single), "top2": sum(sorted(single)[-2:]) / 2,
                            "medoid": single[chosen]}
                np.testing.assert_allclose(individual[b, :, c].numpy(), single, atol=2e-7, rtol=0)
                for name in METHODS:
                    self.assertAlmostEqual(float(scores[name][b, c]), expected[name], places=6)

    def test_top2_keeps_tied_winning_reviews_and_medoid_ties(self):
        self.products = np.array([[1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32)
        self.reviews = np.array([[[1., 0.]] * 5], dtype=np.float32)
        self.queries = self.reviews[:, 0].copy()
        scores, _, selected = self.score()
        self.assertEqual(selected.tolist(), [0])
        np.testing.assert_array_equal(scores["top2"].numpy(), [[1., 0., -1.]])

    def test_full_ranks_and_cutoff_ties_match_stable_full_sort(self):
        scores = np.array([[.8, .9, .9, .9, .1], [-.1, -.1, -.2, -.1, -.3]], dtype=np.float32)
        gold = np.array([3, 2])
        idx, val, ranks = rank_batch(scores, gold, 2)
        order = np.argsort(-scores, axis=1, kind="stable")
        np.testing.assert_array_equal(idx, order[:, :2])
        np.testing.assert_array_equal(ranks, [3, 4])
        np.testing.assert_array_equal(val, np.take_along_axis(scores, idx, axis=1))
        repeated = np.repeat(scores[:, None, :], 5, axis=1)
        np.testing.assert_array_equal(exact_gold_ranks(repeated, gold), np.repeat(ranks[:, None], 5, axis=1))
        verify_predictions(idx, val, ranks, gold, 5)

    def test_batching_and_review_permutations_preserve_scores(self):
        full, _, medoid = self.score()
        permutation = [3, 1, 4, 0, 2]
        other, _, shuffled_medoid = self.score(self.reviews[:, permutation, :])
        np.testing.assert_array_equal(np.array(permutation)[shuffled_medoid.numpy()], medoid.numpy())
        for b in range(3):
            one, _, _ = self.score(self.reviews[b:b + 1], self.queries[b:b + 1])
            for name in METHODS:
                np.testing.assert_allclose(one[name][0].numpy(), full[name][b].numpy(), atol=2e-7, rtol=0)
                np.testing.assert_allclose(other[name].numpy(), full[name].numpy(), atol=2e-7, rtol=0)

    def test_mean_score_identity(self):
        scores, individual, _ = self.score()
        scale = np.linalg.norm(self.reviews.mean(axis=1), axis=1)
        np.testing.assert_allclose(individual.mean(dim=1).numpy(), scores["mean"].numpy() * scale[:, None], atol=2e-7, rtol=0)

    def test_metrics_and_paired_bootstrap(self):
        metrics = rank_metrics(np.array([1, 10, 11, 1001]))
        self.assertEqual(metrics["recall@10"], .5)
        self.assertEqual(metrics["recall@1000"], .75)
        self.assertAlmostEqual(metrics["mrr@10"], .275)
        for actual, reference, expected in (([1, 2], [11, 12], 1.), ([11, 12], [1, 2], -1.), ([1, 20], [1, 20], 0.)):
            comparison = paired_comparison(actual, reference, 42, 1000)
            self.assertEqual(comparison["delta_recall@10"], expected)
            self.assertEqual(comparison["paired_bootstrap_95_interval"], [expected, expected])
        a = paired_comparison([1, 20, 2, 30], [20, 1, 2, 30], 42, 1000)
        self.assertEqual((a["new_hits"], a["new_misses"], a["both_hit"], a["both_miss"]), (1, 1, 1, 1))
        self.assertEqual(a, paired_comparison([1, 20, 2, 30], [20, 1, 2, 30], 42, 1000))

    def test_invalid_vectors_and_saved_predictions_fail(self):
        validate_vectors(self.products, self.products.shape)
        for bad in (np.zeros_like(self.products), self.products.astype(np.float64), self.products * np.nan):
            with self.assertRaises(ValueError):
                validate_vectors(bad, self.products.shape)
        with self.assertRaises(ValueError):
            score_batch(torch.zeros(2, 3), torch.zeros(1, 4, 3), torch.zeros(1, 3))
        with self.assertRaises(ValueError):
            verify_predictions(np.array([[0, 0]]), np.array([[1., .5]]), np.array([1]), np.array([0]), 2)
        with self.assertRaises(ValueError):
            verify_predictions(np.array([[0, 1]]), np.array([[1., .5]]), np.array([2]), np.array([0]), 2)


if __name__ == "__main__":
    unittest.main()
