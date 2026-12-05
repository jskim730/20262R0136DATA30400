from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.modernbert_overlap_fusion import CONTROLS, FEATURES
from review_matching.overlap_submission import TEST_FEATURES, movement, test_features
from review_matching.review_overlap_probe import YEAR_MS


def query(text, year):
    return {"reviews": [{"text": text, "timestamp": year * YEAR_MS}]}


class OverlapSubmissionTests(unittest.TestCase):
    def test_features_use_bank_tails_and_mark_missing_references(self):
        references = [query("red apple crisp", 2010), query("blue phone case", 2018)]
        rows = np.array([[7, 5, 9]])
        features = test_features([query("red apple", 2010)], references, np.array([5, 7]), rows,
                                 np.array([[3., 2., 1.]]), 10,
                                 {"token_pattern": "[a-z]+", "min_df": 1, "max_df_fraction": 1., "chunk": 2})
        column = FEATURES.index
        np.testing.assert_array_equal(features[0, :, column("reference_available")], [1, 1, 0])
        np.testing.assert_allclose(features[0, :, column("ce_log_rank")], -np.log([1, 2, 3]))
        np.testing.assert_allclose(features[0, :, column("ce_logit_gap")], [0., -1., -2.])
        np.testing.assert_allclose(features[0, :, column("review_bank_logtail")], [0., np.log10(2), 0.])
        np.testing.assert_allclose(features[0, :, column("time_bank_logtail")], [0., np.log10(2), 0.])
        np.testing.assert_array_equal(features[0, :, column("ce_scored")], [1, 1, 1])

    def test_reference_only_idf_ignores_other_test_queries(self):
        references = [query("red apple crisp", 2010), query("blue phone case", 2018)]
        options = {"token_pattern": "[a-z]+", "min_df": 1, "max_df_fraction": 1., "chunk": 2}
        rows, values = np.array([[7, 5, 9]]), np.array([[3., 2., 1.]])
        args = (references, np.array([5, 7]), rows, values, 10, options, "references")
        alone = test_features([query("red apple", 2010)], *args)
        crowd = test_features([query("red apple", 2010)] + [query("red red zebra", 2010)] * 3,
                              references, np.array([5, 7]), np.repeat(rows, 4, 0), np.repeat(values, 4, 0),
                              10, options, "references")
        np.testing.assert_allclose(crowd[:1], alone)
        shared = test_features([query("red apple", 2010)] + [query("red red zebra", 2010)] * 3,
                               references, np.array([5, 7]), np.repeat(rows, 4, 0), np.repeat(values, 4, 0),
                               10, options, "all")
        column = FEATURES.index("review_cosine")
        self.assertFalse(np.allclose(shared[0, :, column], alone[0, :, column]))
        with self.assertRaises(ValueError):
            test_features([query("red", 2010)], *args[:-1], "test")

    def test_movement_counts_entries_by_training_membership_and_rank(self):
        before, after = np.array([[1, 2], [4, 5]]), np.array([[1, 3], [4, 5]])
        is_train = np.zeros(6, dtype=bool)
        is_train[3] = True
        report = movement(before, after, is_train, [{1: 1, 2: 2, 3: 15}, {4: 1, 5: 2}])
        self.assertEqual(report["changed_queries"], 1)
        self.assertEqual((report["entered"], report["entered_training_products"]), (1, 1))
        self.assertEqual(report["left_training_products"], 0)
        self.assertEqual(report["entered_from_ranks"], {"11-20": 1, "21-50": 0, "51+": 0})

    def test_pool_methods_only_need_test_features(self):
        for method in ("ce_only", "ce_availability", "ce_text", "ce_time", "ce_text_time"):
            self.assertTrue(set(CONTROLS[method]) <= TEST_FEATURES, method)
        self.assertFalse(set(CONTROLS["ce_expanded_text_time"]) <= TEST_FEATURES)


if __name__ == "__main__":
    unittest.main()
