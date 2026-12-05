"""Regression tests for document-expansion pairing, score assembly and evaluation."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.document_expansion import evaluate, five_review
from review_matching.contriever_stage2_rrf import stage2_candidates
from review_matching.document_expansion_evaluation import (assess, fusion_inputs, fusion_method, logits_for, select,
                                                           temperature_for, verdict)
from review_matching.document_expansion_inputs import allocate, review_bundles, review_month, training_group
from review_matching.document_expansion_scoring import (
    Cohort, attachment_bank, attachment_plan, train_cohort, write_train_negatives,
)
from review_matching.modernbert_training import sample_group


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
                                None, None, "train", False, False, -1, None)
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

    def test_d_only_selection_and_assessment_keep_matched_control_optional(self):
        cfg = {"probe": {"fit_overlap": .45, "overlap_rates": [.45], "seed": 42, "logistic_l2": 1.,
                         "bootstrap_samples": 200}, "folds": 5, "noninferiority_margin": .01}
        count = 20
        rows = np.tile(np.arange(12), (count, 1))
        baseline = np.tile(np.linspace(-1.0, 1.0, 12), (count, 1))
        gold = np.arange(count) % 12
        expanded = baseline.copy()
        expanded[np.arange(count), gold] += 3
        data = Cohort(np.arange(count), rows, baseline, "fixture", {"0.45": np.arange(count) < 9},
                      np.ones(count, dtype=bool))
        retrieval = SimpleNamespace(gold=gold)

        def score_receipt(path, *_):
            arm, epoch = path.split(":")
            scores = {"scores": expanded if arm == "D_new" else baseline}
            return scores, {"arm": arm, "epoch": int(epoch), "checkpoint_sha256": path}, {}

        def scenario_view(_retrieval, _data, _evidence, pos, _rate):
            return np.zeros(12, dtype=bool), np.zeros((len(pos), 12, 3))

        with (patch("review_matching.document_expansion_evaluation.read_scores", side_effect=score_receipt),
              patch("review_matching.document_expansion_evaluation.dev_evidence"),
              patch("review_matching.document_expansion_evaluation.scenario", side_effect=scenario_view)):
            with self.assertRaisesRegex(ValueError, "C_new and D_new"):
                select(cfg, retrieval, data, ["D_new:2"])
            with self.assertRaisesRegex(ValueError, "only D_new"):
                select(cfg, retrieval, data, ["D_new:2", "C_new:2"], d_only=True)
            preliminary = select(cfg, retrieval, data, ["D_new:3", "D_new:2"], d_only=True)
            self.assertEqual(preliminary["comparison_mode"], "d_only")
            self.assertEqual(set(preliminary["selected_fused"]), {"B0", "D_new"})
            self.assertEqual(preliminary["selected_fused"]["D_new"]["epoch"], 2)
            self.assertFalse(preliminary["stop_before_test"])
            matched = select(cfg, retrieval, data, ["D_new:3", "D_new:2", "C_new:2"])
            self.assertEqual(matched["comparison_mode"], "matched_control")
            self.assertEqual(preliminary["selected_fused"]["D_new"], matched["selected_fused"]["D_new"])
            with self.assertRaisesRegex(ValueError, "five-review diagnostic"):
                assess(cfg, retrieval, data, data, preliminary, {"D_new": "D_new:2"})
            five = {"comparisons": {"D_new_vs_B0": {"overall": {"delta_recall@10": 0.0}}}}
            report = assess(cfg, retrieval, data, data, preliminary, {"D_new": "D_new:2"}, five)
        self.assertEqual(report["comparison_mode"], "d_only")
        comparisons = report["rates"]["0.45"]["comparisons"]
        self.assertIn("D_new_vs_B0", comparisons)
        self.assertIn("D_new_pure_vs_B0_pure", comparisons)
        self.assertNotIn("D_new_vs_C_new", comparisons)

    def test_five_review_requires_b0_and_d_without_the_matched_control(self):
        args = SimpleNamespace(five_run=["D_new=scores"], smoke=False)
        with (patch("review_matching.document_expansion.dataset"),
              patch("review_matching.document_expansion.selected_scores", return_value={"D_new": {}})):
            with self.assertRaisesRegex(ValueError, "for B0$"):
                five_review({}, args, None, None, {"comparison_mode": "d_only"})
            with self.assertRaisesRegex(ValueError, "for B0, C_new$"):
                five_review({}, args, None, None, {"comparison_mode": "matched_control"})

    def test_stage2_submission_checks_policy_and_handles_missing_test_baseline(self):
        policy = {"constant": 60}
        entry = {"run": "fit", "epoch": 3, "checkpoint_sha256": "epoch3"}
        selection = {"stage2_rrf": policy, "selected_fused": {"D_new": entry}}
        assessment = {"stage2_rrf": policy, "selection_sha256": "selection", "status": "pass",
                      "assessment_runs": {"D_new": "assessment"}}
        args = SimpleNamespace(mode="submit", smoke=False, selection="selection", assessment="assessment",
                               arm="D_new", epoch=3, test_run="test", full_review=False)
        dev = SimpleNamespace(rows=np.arange(12)[None, :])
        test = SimpleNamespace(baseline=None)
        with (patch("review_matching.document_expansion.dataset"),
              patch("review_matching.document_expansion.resolve", side_effect=Path),
              patch("review_matching.document_expansion.read_json", side_effect=lambda p:
                    selection if p.parent == Path("selection") else assessment),
              patch("review_matching.document_expansion.file_sha256", return_value="selection"),
              patch("review_matching.document_expansion.cohort", side_effect=[dev, test]),
              patch("review_matching.document_expansion.selected_scores", return_value={"D_new": {}}),
              patch("review_matching.document_expansion.join_probe_scores"),
              patch("review_matching.document_expansion.read_scores",
                    return_value=({}, {**entry, "arm": "D_new"}, {})),
              patch("review_matching.document_expansion.submissions", return_value={}) as submit,
              patch("review_matching.document_expansion.transition") as transition):
            assessment["stage2_rrf"] = {"constant": 20}
            with self.assertRaisesRegex(ValueError, "same RRF policy"):
                evaluate({"stage2_rrf": policy}, args, None, None)
            submit.assert_not_called()
            assessment["stage2_rrf"] = policy
            report = evaluate({"stage2_rrf": policy}, args, None, None)
            self.assertEqual(report["stage2_rrf"], policy)
            self.assertEqual(report["transition"]["status"], "unavailable")
            submit.assert_called_once()
            transition.assert_not_called()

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
        plan = attachment_plan(2, (0, 1, 2), rows, bank, orders, None, "probe", True, False, 0, None)
        self.assertEqual(plan["base"][0][1][0][3:], (0, (3, 4)))
        self.assertEqual(plan["base"][1][1][0][3:], (-1, ()))
        self.assertEqual(plan["extra"], [(1, ((2, 1, (0, 1, 2), 2, (3, 4)),))])
        self.assertEqual([c for c, _ in plan["bare"]], [0])
        bundles = review_bundles("item", 42)
        self.assertEqual(bundles, review_bundles("item", 42))
        self.assertEqual(len({r for bundle in bundles for r in bundle}), 5)
        plan = attachment_plan(0, tuple(range(5)), rows, np.array([0, 2, -1]), None,
                               lambda _: bundles, "test", True, True, -1, None)
        self.assertEqual([len(specs) for _, specs in plan["base"]], [3, 3, 1])
        self.assertEqual([len(specs[0][-1]) for _, specs in plan["full"]], [5, 5])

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

    def test_fusion_method_requires_stage2_rrf_candidates(self):
        self.assertEqual(fusion_method({}), "ce_text_time")
        self.assertEqual(fusion_method({"fusion_method": "ce_time"}), "ce_time")
        self.assertEqual(fusion_method({"stage2_rrf": {"constant": 60}}, "ce_text_time_rrf"), "ce_text_time_rrf")
        with self.assertRaises(ValueError):
            fusion_method({}, "ce_text_time_rrf")
        with self.assertRaises(ValueError):
            fusion_method({"stage2_rrf": {"constant": 60}}, "rrf_only")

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

    def test_decision_uses_five_review_confirmation(self):
        uncertain = {"overall": {"paired_bootstrap_95_interval": [0., 0.05]},
                     "no_overlap": {"paired_bootstrap_95_interval": [-.04, -.02]}}
        self.assertEqual(verdict(uncertain, .01, 0.), "inconclusive")
        self.assertEqual(verdict(uncertain, .01, -.015), "confirmed_no_overlap_loss")
        for missing in (None, float("nan")):
            with self.assertRaises(ValueError):
                verdict(uncertain, .01, missing)
