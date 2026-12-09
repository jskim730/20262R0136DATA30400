"""Regression tests for document-expansion pairing, score assembly and evaluation."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.reranker.expansion_evaluation import fusion_inputs, logits_for, temperature_for
from review_matching.reranker.expansion_inputs import allocate, review_bundles, review_month, training_group
from review_matching.reranker.expansion_scoring import attachment_bank, attachment_plan, train_cohort, write_train_negatives
from review_matching.reranker.training import sample_group
from review_matching.retrieval.stage2_rrf import stage2_candidates


class DocumentExpansionTests(unittest.TestCase):
    def test_train_score_candidates_and_negatives_are_pinned_and_bare(self):
        indices = np.array([3, 1])
        gold = np.array([0, 51, 52, 53])
        negatives = np.tile(np.arange(51), (len(indices), 1))
        retrieval = SimpleNamespace(gold=gold, data=SimpleNamespace(catalog=range(54)),
                                    load_mining=lambda *_: (indices, negatives, "mining-sha"))
        cfg = {"base": {}, "mining_run": "fixture"}
        cohort, mining_sha = train_cohort(cfg, retrieval, False)
        self.assertEqual(mining_sha, "mining-sha")
        np.testing.assert_array_equal(cohort.indices, indices)
        np.testing.assert_array_equal(cohort.rows[:, 0], gold[indices])
        np.testing.assert_array_equal(cohort.rows[:, 1:], negatives[:, :50])
        bank = attachment_bank(retrieval, "train")
        plans = attachment_plan(indices[0], tuple(range(5)), cohort.rows[0], bank,
                                None, None, "train", False, -1)
        self.assertEqual(len(plans["base"]), 51)
        self.assertTrue(all(specs[0][2:] == (tuple(range(5)), -1, ()) for _, specs in plans["base"]))
        scores = np.zeros((2, 51), dtype=np.float32)
        scores[0, 50] = 1
        scores[1, 0] = -1
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder)/"scores.npz", Path(folder)/"hard_negatives.npz"
            np.savez(source, rows=cohort.rows, scores=scores, query_rows=indices)
            report = write_train_negatives(source, output)
            self.assertEqual(report["in_sample_recall_at_10"], .5)
            self.assertEqual(report["mean_top10_negatives"], 9.5)
            with np.load(output, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["query_rows"], indices)
                np.testing.assert_array_equal(saved["rows"][0], [49, *range(9)])
                np.testing.assert_array_equal(saved["rows"][1], np.arange(10))

    def test_stage2_rrf_can_promote_an_item_outside_both_original_sources(self):
        epoch5 = np.array([[3, 4, 5], [3, 4, 5]])
        lexical = np.array([[6, 7, 8], [6, 7, 8]])
        stage2 = np.array([[1, 2, 9], [9, 4, 5]])
        policy = {"constant": 1, "weights": {"epoch5": .5, "bm25": .2, "stage2": .3}}
        ranked = stage2_candidates(epoch5, lexical, stage2, 3, policy)
        np.testing.assert_array_equal(ranked, [[3, 4, 1], [4, 3, 5]])


    def test_m_mask_and_legacy_negative_order(self):
        settings = {"negative_buckets": [[1, 10, 3], [11, 30, 2], [31, 100, 1], [101, 200, 1]],
                    "group_size": 8}
        negatives = np.arange(1, 201)
        expected = sample_group(negatives, 0, 13, 3, 42, settings)
        for known in (False, True):
            bank = np.full(201, -1, dtype=int)
            if known:
                bank[:] = np.arange(201)
            bank[0] = 13
            rows, label, query, refs, m = training_group(
                negatives, 0, 13, 3, 42, settings, bank, [0, 1, 0, 0], True)
            np.testing.assert_array_equal(rows, expected[0])
            self.assertEqual(label, expected[1])
            self.assertEqual(m, 7 if known else 0)
            self.assertTrue(all(len(r) == (2 if known else 0) for r in refs))
            self.assertFalse(set(query).intersection(refs[label]))
            _, _, query, refs, _ = training_group(negatives, 0, 13, 3, 42, settings, bank, [0, 0, 0, 1], True)
            self.assertEqual(len(query), 5)
            self.assertTrue(all(not r for r in refs))

    def test_budget_range_and_month(self):
        self.assertEqual(allocate([20, 3, 7], 16), [7, 3, 6])
        self.assertEqual(allocate([2, 1], 100), [2, 1])
        self.assertEqual(allocate([20, 3, 7], 0), [0, 0, 0])
        self.assertEqual(review_month({"timestamp": 0}), "1970-01")
        self.assertIsNone(review_month({"timestamp": None}))
        self.assertIsNone(review_month({"timestamp": 10 ** 100}))

    def test_sparse_probe_and_test_attachment_plans(self):
        rows = np.arange(3)
        orders = np.repeat(np.arange(5)[None, :], 3, axis=0)
        bank = np.array([0, -4, -1])
        plan = attachment_plan(2, (0, 1, 2), rows, bank, orders, None, "probe", True, 0)
        self.assertEqual(plan["base"][0][1][0][3:], (0, (3, 4)))
        self.assertEqual(plan["base"][1][1][0][3:], (-1, ()))
        self.assertEqual(plan["extra"], [(1, ((2, 1, (0, 1, 2), 2, (3, 4)),))])
        self.assertEqual([c for c, _ in plan["bare"]], [0])
        bundles = review_bundles("item", 42)
        self.assertEqual(bundles, review_bundles("item", 42))
        self.assertEqual(len({r for bundle in bundles for r in bundle}), 5)
        plan = attachment_plan(0, tuple(range(5)), rows, np.array([0, 2, -1]), None,
                               lambda _: bundles, "test", True, -1)
        self.assertEqual([len(specs) for _, specs in plan["base"]], [3, 3, 1])
        self.assertEqual(plan["full"], [])

    def test_scaled_gap_and_sparse_substitution(self):
        rows = np.array([[0, 2, 4], [1, 2, 0]])
        base = np.array([[2, 3, 0], [4, 1, 1]], dtype=np.float32)
        scores = {"rows": rows, "scores": base, "extra_query": np.array([0, 1]),
                  "extra_column": np.array([2, 1]), "extra_scores": np.array([4, 7])}
        np.testing.assert_array_equal(logits_for(scores, np.array([True, False, False, False, True])),
                                      np.array([[2, 3, 4], [4, 1, 1]]))
        attachable = np.array([[False, True, False], [False, False, True]])
        evidence = np.arange(18).reshape(2, 3, 3)
        unit, double = temperature_for(base, base, attachable), temperature_for(2*base, base, attachable)
        self.assertAlmostEqual(unit, 1.0)
        self.assertAlmostEqual(double, 2.0)
        first = fusion_inputs(rows, base, evidence, unit, "ce_text_time")
        scaled = fusion_inputs(rows, 2*base, evidence, double, "ce_text_time")
        np.testing.assert_array_equal(first[0], scaled[0])
        np.testing.assert_allclose(first[1], scaled[1])
        np.testing.assert_array_equal(first[1][0, :, 2], [3, 0, 6])

    def test_rrf_feature_is_original_column_and_keeps_base_features(self):
        rows = np.array([[10, 11, 12, 13], [20, 21, 22, 23]])
        logits = np.array([[0.1, 2.0, 1.0, 3.0], [5.0, 4.0, 3.0, 2.0]])
        evidence = np.arange(24, dtype=float).reshape(2, 4, 3)
        base_items, base = fusion_inputs(rows, logits, evidence, 1.0, "ce_text_time")
        items, features = fusion_inputs(rows, logits, evidence, 1.0, "ce_text_time_rrf")
        np.testing.assert_array_equal(items, base_items)
        np.testing.assert_array_equal(features[..., :-1], base)
        np.testing.assert_array_equal(items[0], [13, 11, 12, 10])
        np.testing.assert_allclose(features[0, :, -1], -np.log1p([3, 1, 2, 0]))
        np.testing.assert_allclose(features[1, :, -1], -np.log1p([0, 1, 2, 3]))


    def test_temperature_ignores_boosts_on_attachable_candidates(self):
        rng = np.random.default_rng(0)
        reference = rng.normal(size=(4, 40))
        attachable = np.zeros(reference.shape, bool)
        attachable[:, ::3] = True
        boosted = reference.copy()
        boosted[attachable] += 6.0
        self.assertAlmostEqual(temperature_for(boosted, reference, attachable), 1.0)
        self.assertAlmostEqual(temperature_for(1.5 * reference, reference, attachable), 1.5)
        with self.assertRaises(ValueError):
            temperature_for(reference, np.full(reference.shape, np.nan), attachable)

    def test_deep_fallback_matches_sample_group(self):
        settings = {"negative_buckets": [[1, 3, 1], [101, 102, 2]], "deep_fallback": [4, 10], "group_size": 4}
        negatives = np.arange(1, 102)
        bank = np.full(200, -1, dtype=int)
        bank[0] = 7
        for epoch in (1, 2, 3):
            expected = sample_group(negatives, 0, 7, epoch, 42, settings)
            rows, label, *_ = training_group(negatives, 0, 7, epoch, 42, settings, bank, [0, 1, 0, 0], False)
            np.testing.assert_array_equal(rows, expected[0])
            self.assertEqual(label, expected[1])
