import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.postprocess.boundary import selected_items
from review_matching.postprocess.test_scores import category_prior, center, snapshot
from review_matching.postprocess.unified_rescorer import (FEATURES, Rescorer, Signals, candidate_columns, centered,
                                                          feature_tensor, top_ten)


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

    def test_centered_only_over_visible(self):
        visible = np.array([[True, True, True, False]])
        np.testing.assert_allclose(centered(np.array([[1., 2., 3., 10.]]), visible), [[-1., 0., 1., 0.]])

    def test_features_mask_reference_and_profile_evidence(self):
        rng = np.random.default_rng(0)
        q, n = 20, 40
        linked = rng.random((q, n)) < .4
        signals = Signals(rng.normal(size=(q, n)), np.where(linked, rng.random((q, n)), 0.), rng.normal(size=(q, n)),
                          3*rng.random((q, n)), linked, rng.integers(-1, 4, size=(q, n)))
        columns = candidate_columns(signals.base, 30)
        x = feature_tensor(signals, columns, rng.normal(size=columns.shape), rng.normal(size=columns.shape))
        on = np.take_along_axis(linked, columns, 1)
        self.assertEqual(x.shape, (q, 30, len(FEATURES)))
        self.assertTrue((x[..., FEATURES.index("reference_metadata")][~on] == 0).all())
        self.assertTrue((x[..., FEATURES.index("bare_profile")][on] == 0).all())
        self.assertTrue((np.diff(x[..., 0], axis=1) <= 0).all())

    def test_zero_weight_offset_rescorer_keeps_base_order(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(5, 30, len(FEATURES)))
        x[..., 0] = -np.sort(-rng.normal(size=(5, 30)), axis=1)
        columns = np.tile(np.arange(30), (5, 1))
        model = Rescorer(np.zeros(len(FEATURES)), np.ones(len(FEATURES)), np.zeros(len(FEATURES)), True)
        top = top_ten(columns, model.score(x))
        np.testing.assert_array_equal(top, columns[:, :10])
        items = np.arange(5*30).reshape(5, 30)
        np.testing.assert_array_equal(selected_items(items, top), items[:, :10])


if __name__ == "__main__":
    unittest.main()
