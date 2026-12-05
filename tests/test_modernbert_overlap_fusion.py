import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.encoder_data import file_sha256
from review_matching.modernbert_overlap_fusion import CONTROLS, FEATURES, ce_columns, load_scores
from review_matching.overlap_split import review_orders, take_reviews


class ModernBertOverlapFusionTests(unittest.TestCase):
    def test_review_orders_are_fixed_permutations_and_split_disjointly(self):
        orders = review_orders(6, 42)
        np.testing.assert_array_equal(orders, review_orders(6, 42))
        self.assertFalse(np.array_equal(orders, review_orders(6, 43)))
        self.assertTrue(all(sorted(row) == list(range(5)) for row in orders.tolist()))
        row = {"reviews": [{"text": f"r{j}"} for j in range(5)]}
        probe, reference = take_reviews(row, orders[0, :3]), take_reviews(row, orders[0, 3:])
        texts = [r["text"] for r in probe["reviews"] + reference["reviews"]]
        self.assertEqual(sorted(texts), [f"r{j}" for j in range(5)])
        with self.assertRaises(ValueError):
            take_reviews({"reviews": row["reviews"][:4]}, [0])

    def test_unscored_products_sit_below_the_weakest_pool_candidate(self):
        gaps, scored = ce_columns(np.array([[3., 1., -2.]]), 5)
        np.testing.assert_allclose(gaps, [[0., -2., -5., -6., -6.]])
        np.testing.assert_array_equal(scored, [[1., 1., 1., 0., 0.]])
        with self.assertRaises(ValueError):
            ce_columns(np.zeros((1, 3)), 2)

    def test_controls_use_known_features(self):
        self.assertEqual(FEATURES[0], "ce_log_rank")
        self.assertTrue(all(name in FEATURES for names in CONTROLS.values() for name in names))

    def test_scores_are_sorted_and_split_is_checked(self):
        cfg = {"seed": 7, "probe_reviews": 3}
        orders = review_orders(10, 7)
        query_rows = np.array([4, 1])
        rows = np.array([[5, 6, 7], [8, 9, 3]], dtype=np.int32)
        logits = np.array([[0., 2., 1.], [1., 1., 3.]], dtype=np.float32)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def write(chosen):
                np.savez(folder / "probe_candidates.npz", rows=rows, query_rows=query_rows, probe_reviews=chosen)
                np.savez(folder / "probe_epoch_02_logits.npz", scores=logits, completed=2)
                (folder / "execution.json").write_text(json.dumps(
                    {"mode": "score-overlap-probes", "smoke": True, "probe": cfg}), encoding="utf-8")
                (folder / "summary.json").write_text(json.dumps(
                    {"status": "complete", "epoch": 2, "artifact_sha256": {
                        name: file_sha256(folder / name)
                        for name in ("probe_candidates.npz", "probe_epoch_02_logits.npz")}}), encoding="utf-8")

            write(orders[query_rows, :3])
            loaded_rows, pool, sorted_logits, *_ = load_scores(folder, cfg, 10)
            np.testing.assert_array_equal(loaded_rows, query_rows)
            np.testing.assert_array_equal(pool, [[6, 7, 5], [3, 8, 9]])
            np.testing.assert_allclose(sorted_logits, [[2., 1., 0.], [3., 1., 1.]])
            with self.assertRaises(ValueError):
                load_scores(folder, {**cfg, "probe_reviews": 2}, 10)
            write(orders[query_rows, :3][::-1])
            with self.assertRaises(ValueError):
                load_scores(folder, cfg, 10)


if __name__ == "__main__":
    unittest.main()
