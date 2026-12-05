from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.sinkhorn_assignment import sinkhorn_offsets, top1_duplicate_excess
from review_matching.submission_postprocess import top_ten


class SinkhornAssignmentTests(unittest.TestCase):
    def test_no_conflict_keeps_offsets_zero(self):
        rows = np.array([[0, 1], [2, 3]])
        scores = np.array([[2., 0.], [1., 0.]])
        offsets, _, log_v, info = sinkhorn_offsets(rows, scores, 1.0)
        self.assertTrue(info["converged"])
        np.testing.assert_array_equal(log_v, 0.)
        np.testing.assert_array_equal(offsets, 0.)

    def test_hub_is_penalized_and_weaker_claimant_moves(self):
        # Both queries prefer item 0; query 0 claims it more strongly.
        rows = np.array([[0, 1], [0, 2]])
        scores = np.array([[4., 0.], [1., 0.]])
        offsets, items, log_v, info = sinkhorn_offsets(rows, scores, 1.0)
        self.assertTrue(info["converged"])
        self.assertLess(log_v[items.tolist().index(0)], 0.)
        self.assertLessEqual(info["max_column_mass"], 1 + 1e-6)
        self.assertLess(info["max_row_mass_error"], 1e-6)
        self.assertLess(info["max_slackness_violation"], 1e-5)
        ranked = top_ten(rows, scores + offsets)
        np.testing.assert_array_equal(ranked[:, 0], [0, 2])

    def test_constraints_hold_on_random_dense_problem(self):
        rng = np.random.default_rng(0)
        rows = np.stack([rng.choice(40, 8, replace=False) for _ in range(30)])
        scores = rng.normal(size=rows.shape) * 3
        _, _, log_v, info = sinkhorn_offsets(rows, scores, 0.7, tolerance=1e-9, max_iterations=20000)
        self.assertTrue(info["converged"])
        self.assertTrue(np.all(log_v <= 0))
        self.assertLessEqual(info["max_column_mass"], 1 + 1e-6)
        self.assertLess(info["max_slackness_violation"], 1e-5)
        shifted = sinkhorn_offsets(rows, scores + rng.normal(size=(30, 1)), 0.7, tolerance=1e-9,
                                   max_iterations=20000)[2]
        np.testing.assert_allclose(shifted, log_v, atol=1e-6)

    def test_rejects_padding_and_bad_temperature(self):
        with self.assertRaises(ValueError):
            sinkhorn_offsets(np.array([[0, -1]]), np.zeros((1, 2)), 1.0)
        with self.assertRaises(ValueError):
            sinkhorn_offsets(np.array([[0, 1]]), np.zeros((1, 2)), 0.)

    def test_duplicate_excess(self):
        self.assertEqual(top1_duplicate_excess(np.array([[1, 2], [1, 3], [4, 5]])), 1)


if __name__ == "__main__":
    unittest.main()
