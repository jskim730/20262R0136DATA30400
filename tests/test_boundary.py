import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.postprocess.boundary import BoundaryPairs, ballot, decide, select_exchange
from review_matching.postprocess.metadata_exchange import Pool, best_exchange, calibration_scale
from review_matching.postprocess.test_scores import Snapshot, category_prior, center, snapshot


class BoundaryTest(unittest.TestCase):
    def test_center_uses_masked_median(self):
        values = np.array([[1., 5., 9., 100.]])
        mask = np.array([[True, True, True, False]])
        np.testing.assert_array_equal(center(values, mask), [[-4., 0., 4., 0.]])

    def test_category_prior_weights_groups(self):
        sizes = np.array([0, 20, 40, 190])
        cfg = {"reference_size": 40, "groups": {"large": [190], "small": [20]}, "weights": {"large": 1., "small": .5}}
        np.testing.assert_allclose(category_prior(sizes, cfg), [0., .5*np.log(2.), 0., np.log(40/190)])

    def test_snapshot_keeps_slots_and_refills_tail(self):
        order = np.array([[5, 4, 3, 2, 1, 0, 6, 7, 8, 9, 10, 11]])
        top = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 11]])
        result = snapshot(order, top)
        np.testing.assert_array_equal(result.order, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 9, 10]])

    def test_ballot_reports_unique_majority(self):
        mode, share, unique = ballot(np.array([[1]*9 + [0], [0]*5 + [1]*5]), 2)
        np.testing.assert_array_equal(mode[:1], [1])
        np.testing.assert_allclose(share, [.9, .5])
        np.testing.assert_array_equal(unique, [True, False])

    def test_decide_prefers_larger_qq_margin_then_root(self):
        state = Snapshot(np.arange(12)[None].repeat(3, 0), None)
        original = state.order[:, :10]
        leaf_top, qq_top, root = (original.copy() for _ in range(3))
        leaf_top[:, 9], qq_top[:, 0], root[:, 5] = 10, 11, 10
        result = decide(state, (leaf_top, np.array([1., 2., -1.])), root, (qq_top, np.array([.5, 3., -1.])))
        np.testing.assert_array_equal(result[:, 9], [10, 9, 9])
        np.testing.assert_array_equal(result[:, 0], [0, 11, 0])
        np.testing.assert_array_equal(result[:, 5], [5, 5, 10])

    def test_select_exchange_never_touches_rank_ten_or_references(self):
        rng = np.random.default_rng(0)
        q, tail = 50, 20
        order = np.tile(np.arange(30), (q, 1))
        reference = rng.random((q, 30)) < .3
        allowed = ~reference[:, :10, None] & ~reference[:, None, 10:]
        pairs = BoundaryPairs(order, reference, np.ones((q, 30), bool), allowed,
                              np.ones((q, 10, tail), bool), rng.normal(size=(q, 10, tail)), None)
        current = order[:, :10].copy()
        result = select_exchange(current, pairs)
        changed = result != current
        self.assertTrue((changed.sum(1) <= 1).all())
        self.assertFalse(changed[:, 9].any() or (changed & reference[:, :10]).any())

    def test_best_exchange_takes_the_largest_positive_margin(self):
        columns = np.arange(13)[None]
        candidates = Pool(columns, np.zeros((1, 13), int), np.zeros((1, 10, 3)))
        evidence = np.zeros((1, 13))
        evidence[0, 3], evidence[0, 11] = -1., 2.
        allowed = np.ones((1, 10, 3), bool)
        np.testing.assert_array_equal(best_exchange(candidates, evidence, 1., allowed)[0, 3], 11)
        np.testing.assert_array_equal(best_exchange(candidates, evidence, 0., allowed), columns[:, :10])

    def test_calibration_scale_recovers_a_linear_scale(self):
        rng = np.random.default_rng(1)
        full = rng.normal(size=(40, 8))
        visible = rng.random((40, 8)) < .7
        self.assertAlmostEqual(calibration_scale(full, .25*full + 3., visible), .25)


if __name__ == "__main__":
    unittest.main()
