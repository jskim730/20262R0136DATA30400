"""Regression checks for matched D_new groups and the mixed objective."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.dnew_continuation import group_plan, top_wrong
from review_matching.dnew_continuation_pairs import ContinuationPairs, Plan, Targets, Teacher, column_groups, remine
from review_matching.document_expansion_evaluation import teacher_replacements, verify_teacher_replacements
from review_matching.modernbert_training import sample_group


SETTINGS = {"group_size": 8, "negative_buckets": [[1, 10, 3], [11, 30, 2], [31, 100, 1], [101, 200, 1]],
            "deep_fallback": [201, 500]}
OPTIONS = {"temperature": .89, "ssl_weight": 1.0,
           "ssl_buckets": [[2, 10, 3], [11, 30, 2], [31, 100, 1], [101, 200, 1]]}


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

    def test_column_uses_rrf_fallback_and_reassigns_an_unusable_anchor(self):
        train = np.arange(10) + 100
        gold = np.arange(10)
        rows = np.asarray([[item for item in range(10) if item not in (owner, 0)][:8] for owner in range(10)])
        hard = rows[:, :2]
        anchors, confusers, fallback = column_groups(rows, hard, train, gold, 10, np.array([0, 1]), 8, 42, 4)
        self.assertNotEqual(anchors[0], 0)
        self.assertEqual(anchors[1], 1)
        for anchor, queries, count in zip(anchors, confusers, fallback, strict=True):
            self.assertEqual(len(set(queries)), 7)
            self.assertNotIn(train[anchor], queries)
            self.assertTrue(all(anchor in rows[q - 100] for q in queries))
            self.assertEqual(count, sum(anchor not in hard[q - 100] for q in queries))

    def test_ssl_attaches_only_training_references_in_original_query_order(self):
        data = SimpleNamespace(catalog_ids=list(range(200)))
        retrieval = SimpleNamespace(data=data, gold=np.array([5, 6]), train=np.array([0]), valid=np.array([1]))
        # Items 5 and 6 get ranks one and two here. Force both into the soft group with the same teacher fixture.
        scores = np.arange(200, dtype=float)
        scores[[5, 6]] = [201, 200]
        rows, ranking = np.arange(200)[None, :], scores[None, :]
        teacher = Teacher(rows, ranking, ranking)
        options = {**OPTIONS, "ssl_buckets": [[2, 2, 1], [3, 10, 2], *OPTIONS["ssl_buckets"][1:]]}
        pairs = ContinuationPairs(retrieval, retrieval.train, None, None, None, None, options, None,
                                  Plan(np.array([0]), {0: 0}, None, {}), teacher)
        specs, targets, attached = pairs.ssl(0, 4, 42)
        by_item = {spec[1]: spec for spec in specs}
        self.assertTrue(all(spec[2] == tuple(range(5)) for spec in specs))
        self.assertEqual((by_item[5][3], len(by_item[5][4])), (0, 2))
        self.assertEqual(by_item[6][3:], (-1, ()))
        self.assertEqual(attached, 1)
        np.testing.assert_array_equal(targets, [scores[spec[1]] for spec in specs])
        pairs.teacher = Teacher(rows, ranking, -ranking)
        raw_specs, raw_targets, raw_attached = pairs.ssl(0, 4, 42)
        self.assertEqual((raw_specs, raw_attached), (specs, attached))
        np.testing.assert_array_equal(raw_targets, -targets)

    def test_teacher_arms_share_query_and_candidate_plan(self):
        rows = np.tile(np.arange(200), (8, 1))
        selection = rows.astype(float)
        teachers = {
            "R3": Teacher(rows, selection, selection),
            "R3_RAW": Teacher(rows, selection, -selection),
        }
        options = {**OPTIONS, "mixed_fraction": .25}
        retrieval = SimpleNamespace(data=SimpleNamespace(query_ids=list(range(8))))
        plans = {
            arm: group_plan(arm, options, retrieval, {**SETTINGS, "sampling_epoch_offset": 3},
                            np.arange(16), None, None, teacher, 42, False)
            for arm, teacher in teachers.items()
        }
        self.assertEqual(plans["R3"].details, plans["R3_RAW"].details)
        self.assertEqual(plans["R3"].mixed, plans["R3_RAW"].mixed)
        self.assertEqual(plans["R3"].details["test_groups"], 4)

    def test_full_data_smoke_covers_training_and_dev_groups(self):
        retrieval = SimpleNamespace(valid=np.arange(20, 30))
        settings = {**SETTINGS, "sampling_epoch_offset": 3, "effective_batch_queries": 4}
        plan = group_plan("R2_FULL", {"mixed_fraction": .25, "smoke_updates": 2}, retrieval, settings,
                          np.arange(30), None, None, None, 42, True)
        np.testing.assert_array_equal(plan.active, [0, 1, 2, 3, 20, 21, 22, 23])
        self.assertEqual((plan.details["groups"], plan.details["test_groups"]), (8, 0))
        full = group_plan("R2_FULL", {"mixed_fraction": .25}, retrieval, settings,
                          np.arange(30), None, None, None, 42, False)
        np.testing.assert_array_equal(full.active, np.arange(30))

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

    def test_full_data_rows_ignore_padding_and_attach_dev_owners(self):
        catalog = 400
        data = SimpleNamespace(catalog_ids=list(range(catalog)))
        retrieval = SimpleNamespace(data=data, gold=np.array([300, 301]), train=np.array([0]), valid=np.array([1]))
        dev_negatives = np.full(500, -1, dtype=np.int32)
        dev_negatives[:199] = np.arange(1, 200)
        negatives = np.stack([np.arange(1, 501), dev_negatives]).astype(np.int32)
        negatives[0, 15] = 301  # dev gold as a negative of the training query (11-30 bucket)
        hard = np.stack([np.arange(201, 211), np.arange(211, 221)]).astype(np.int32)
        rows = np.array([0, 1])
        plan = Plan(rows, {}, None, {})
        settings = {**SETTINGS}
        probabilities = [0., 1., 0., 0.]
        matched = ContinuationPairs(retrieval, rows, negatives, None, None, probabilities, OPTIONS, hard,
                                    plan, None)
        full = ContinuationPairs(retrieval, rows, negatives, None, None, probabilities, OPTIONS, hard,
                                 plan, None, reference_rows=rows)
        self.assertEqual((matched.bank[301], full.bank[301]), (-1, 1))
        attached = 0
        for epoch in range(4, 40):
            specs, target, _ = full.row(1, settings, epoch, 42)
            items = [spec[1] for spec in specs]
            self.assertEqual(items[target], 301)
            self.assertTrue(all(item >= 0 for item in items))
            for spec in full.row(0, settings, epoch, 42)[0]:
                if spec[1] == 301:
                    self.assertEqual((spec[3], len(spec[4])), (1, 2))
                    attached += 1
        self.assertGreater(attached, 0)

    def test_holdout_reference_cleaning_rejects_mismatched_coverage(self):
        rows = np.array([[0, 1, 4], [2, 3, 1]])
        retrieval = SimpleNamespace(gold=np.array([1, 2, 4]), valid=np.array([0]))
        original_summary = {"identity": "old", "artifact_sha256": {"scores.npz": "old-file"}}
        mask, spec = teacher_replacements(rows, retrieval, original_summary)
        np.testing.assert_array_equal(mask, rows == 1)
        self.assertEqual(spec["rescored_pairs"], 2)
        original = {"scores": np.arange(6, dtype=np.float32).reshape(2, 3)}
        cleaned = {**{f"{k}_query": [] for k in ("extra", "full", "bare", "wrong")},
                   "scores": original["scores"].copy()}
        cleaned["scores"][mask] = -10
        receipt = {"teacher_cleaning": spec}
        verify_teacher_replacements(original, cleaned, mask, spec, receipt, {"pairs": 2})
        with self.assertRaisesRegex(ValueError, "replace exactly"):
            verify_teacher_replacements(original, cleaned, mask, spec, receipt, {"pairs": 1})
        cleaned["scores"][0, 0] = -20
        with self.assertRaisesRegex(ValueError, "replace exactly"):
            verify_teacher_replacements(original, cleaned, mask, spec, receipt, {"pairs": 2})

    def test_mixed_loss_uses_unscaled_ce_and_scaled_kl_with_gradients(self):
        pairs = ContinuationPairs.__new__(ContinuationPairs)
        pairs.options = OPTIONS
        teacher = torch.tensor([[3., 0., -2.]])
        logits = torch.tensor([[.1, .4, .7], [.2, .5, .8]], requires_grad=True)
        for hard, soft in (([0], [1]), ([], [1]), ([0], [])):
            labels = [2] if hard else []
            targets = Targets(*(torch.tensor(x, dtype=torch.long) for x in (hard, labels, soft)), teacher)
            actual = pairs.group_loss(logits, targets)
            expected = F.cross_entropy(logits[hard], targets.labels, reduction="sum")
            if soft:
                p = F.softmax(teacher, dim=1)
                expected = expected + (p * (p.log() - F.log_softmax(logits[soft] / .89, dim=1))).sum()
            torch.testing.assert_close(actual, expected)
            grads, = torch.autograd.grad(actual, logits)
            self.assertTrue(grads.isfinite().all())
            self.assertTrue(all(grads[row].abs().sum() > 0 for row in [*hard, *soft]))


if __name__ == "__main__":
    unittest.main()
