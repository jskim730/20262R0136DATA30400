"""Check the candidate budget and ranking contract used by the cross-encoder."""

import io
import sys
import tarfile
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.contriever_hybrid import hybrid_candidates
from review_matching.contriever_hybrid_evaluation import MISS, candidate_gold_ranks, quota_candidates, score_features
from review_matching.contriever_hybrid_kaggle import load_member, popularity_counts
from review_matching.contriever_hybrid_signals import insert_memory, normalized_columns


class HybridCandidateTests(unittest.TestCase):
    def test_rrf_reorders_shared_candidates_and_truncates_to_budget(self):
        dense = np.array([[2, 6, 4], [5, 3, 1]])
        lexical = np.array([[6, 2, 7], [1, 8, 9]])
        np.testing.assert_array_equal(hybrid_candidates(dense, lexical, 2, 20, .5), [[2, 6], [1, 5]])

    def test_misaligned_queries_and_insufficient_dense_depth_are_rejected(self):
        dense = np.array([[2, 6, 4], [5, 3, 1]])
        with self.assertRaises(ValueError):
            hybrid_candidates(dense, dense[:1], 2, 20, .2)
        with self.assertRaises(ValueError):
            hybrid_candidates(dense, dense, 4, 20, .2)

    def test_quota_uses_unique_candidates_and_fills_from_primary(self):
        primary = np.array([[1, 3, 4, 7], [2, 6, 5, 3]])
        secondary = np.array([[1, 3], [2, 8]])
        ranked = quota_candidates(primary, secondary, depth=3, reserve=1)
        np.testing.assert_array_equal(ranked, [[1, 3, 4], [2, 6, 8]])
        np.testing.assert_array_equal(candidate_gold_ranks(ranked, np.array([7, 8])), [MISS, 3])

    def test_column_normalization_matches_full_logsumexp_without_missing_scores(self):
        rows = np.array([[1, 0], [0, 1]])
        scores = np.array([[.6, .5], [.7, .4]])
        dense = np.array([[.5, .6], [.7, .4]])
        scaled = scores / .05
        normalizer = np.logaddexp.reduce(dense / .05, axis=0)
        for method in ("observed", "cutoff"):
            np.testing.assert_allclose(normalized_columns(rows, scores, 2, .05, .5, method),
                                       scaled - .5 * normalizer[rows])

    def test_review_memory_moves_existing_product_or_inserts_a_new_one(self):
        rows = np.array([[3, 5, 6, 2], [0, 7, 1, 8], [2, 5, 7, 8]])
        items = np.array([2, 9, 4])
        eligible = np.array([True, True, False])
        np.testing.assert_array_equal(insert_memory(rows, items, eligible, 2),
                                      [[3, 2, 5, 6], [0, 9, 7, 1], [2, 5, 7, 8]])
        np.testing.assert_array_equal(insert_memory(rows, items, eligible, 4),
                                      [[3, 5, 6, 2], [0, 7, 1, 9], [2, 5, 7, 8]])

    def test_weight_member_is_read_before_stream_advances(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.tar.gz"
            weight = b"fake weight bytes"
            info = tarfile.TarInfo("run/weights.pt")
            info.size = len(weight)
            with tarfile.open(path, "w:gz") as archive:
                archive.addfile(info, io.BytesIO(weight))
                archive.addfile(tarfile.TarInfo("run/another_file"), io.BytesIO())
            self.assertEqual(load_member(path, "weights.pt"), weight)

    def test_lambda_popularity_excludes_current_query_before_scaling(self):
        sources = [(np.array([[2, 1], [2, 0], [2, 0]]), np.array([[4., 3.], [5., 4.], [6., 5.]]))]
        popularity = popularity_counts(sources, 3)
        ids, features = score_features(sources, 0, popularity, popularity_scale=.5)
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_allclose(features[:, -1], [0., np.log(2)])


if __name__ == "__main__":
    unittest.main()
