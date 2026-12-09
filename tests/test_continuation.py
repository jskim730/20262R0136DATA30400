"""Regression checks for matched D_new groups and the mixed objective."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.reranker.continuation import group_plan, top_wrong
from review_matching.reranker.continuation_pairs import remine
from review_matching.reranker.training import sample_group


SETTINGS = {"group_size": 8, "negative_buckets": [[1, 10, 3], [11, 30, 2], [31, 100, 1], [101, 200, 1]],
            "deep_fallback": [201, 500]}


class ContinuationTests(unittest.TestCase):
    def test_remine_preserves_tail_draws_and_repairs_selected_collisions(self):
        rows = np.arange(1, 501, dtype=np.int32)
        for query in range(20):
            baseline, old_gold = sample_group(rows, 0, query, 4, 42, SETTINGS)
            hard = np.arange(31, 41, dtype=np.int32)
            changed = remine(rows, hard, query, 4, 42, SETTINGS)
            candidates, new_gold = sample_group(changed, 0, query, 4, 42, SETTINGS)
            self.assertEqual(old_gold, new_gold)
            self.assertEqual(len(set(candidates)), 8)
            high = (baseline >= 1) & (baseline <= 10)
            self.assertTrue(np.all(np.isin(candidates[high], hard)))
            for first, last, _ in SETTINGS["negative_buckets"][1:]:
                tail = (baseline >= first) & (baseline <= last)
                self.assertTrue(np.all((candidates[tail] >= first) & (candidates[tail] <= last)))
                fixed = tail & ~np.isin(baseline, candidates[high])
                np.testing.assert_array_equal(candidates[fixed], baseline[fixed])


    def test_full_data_smoke_covers_training_and_dev_groups(self):
        retrieval = SimpleNamespace(valid=np.arange(20, 30))
        settings = {**SETTINGS, "sampling_epoch_offset": 3, "effective_batch_queries": 4}
        active, details = group_plan("R2_FULL", {"smoke_updates": 2}, retrieval, settings, np.arange(30), True)
        np.testing.assert_array_equal(active, [0, 1, 2, 3, 20, 21, 22, 23])
        self.assertEqual((details["groups"], details["pairs"]), (8, 8 * settings["group_size"]))
        full, _ = group_plan("R2_FULL", {}, retrieval, settings, np.arange(30), False)
        np.testing.assert_array_equal(full, np.arange(30))

    def test_top_wrong_skips_gold_and_ranks_within_the_pool(self):
        rows = np.array([np.arange(100, 160)])
        scores = np.zeros((1, 60))
        scores[0, 0] = 9  # gold
        scores[0, 55] = 8  # outside the first 50 non-gold candidates
        scores[0, [3, 7]] = [5, 6]
        hard = top_wrong(rows, scores, np.array([100]), 50)
        self.assertEqual(hard.shape, (1, 10))
        self.assertEqual(hard[0, :2].tolist(), [107, 103])
        self.assertNotIn(100, hard)
        self.assertNotIn(155, hard)


if __name__ == "__main__":
    unittest.main()
