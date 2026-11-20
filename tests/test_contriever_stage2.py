"""Verify candidate ordering and source quotas in Stage 2 mining."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_matching.contriever_maxsim_data import ExperimentData, Tokens
from review_matching.contriever_maxsim_model import encode_padded
from review_matching.contriever_stage2_mining import fusion_rank, sample_stage2
from review_matching.contriever_stage2_training import interval_plan, load_config


class CandidateData:
    train = np.array([0])
    gold = np.array([0])
    allowed = np.arange(1600) != 1  # Catalog row 1 is a validation gold item.
    random = np.flatnonzero(allowed)
    eligible = ExperimentData.eligible


class Stage2SamplingTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs/contriever_maxsim_stage2.json")
        self.data = CandidateData()
        self.dense = np.arange(2, 502)
        self.same = np.arange(600, 620)
        self.lexical = np.arange(700, 1200)

    def test_rrf_fuses_ids_not_score_scales_and_breaks_ties_by_catalog_row(self):
        self.assertEqual(fusion_rank(np.array([4, 2]), np.array([2, 4]), 20, .5).tolist(), [2, 4])
        self.assertEqual(fusion_rank(np.array([9, 3]), np.array([4, 3]), 20, .2).tolist(), [3, 9, 4])

    def test_group_32_uses_requested_bands_and_excludes_validation_gold(self):
        hybrid = np.r_[np.column_stack((self.dense[:50], np.arange(1000, 1050))).ravel(),
                       np.arange(1100, 1500)]
        args = (self.data, 0, 1, self.config, self.dense, hybrid, self.same, np.r_[0, 1, self.lexical])
        candidates, fallbacks = sample_stage2(*args)
        self.assertEqual((candidates, fallbacks), sample_stage2(*args))
        self.assertEqual((len(candidates), len(set(candidates)), candidates[0]), (32, 32, 0))
        self.assertNotIn(1, candidates)
        self.assertEqual(fallbacks, 0)
        self.assertTrue(set(candidates[1:7]) <= set(self.same))
        self.assertTrue(set(candidates[7:11]) <= set(self.lexical[:100]))
        self.assertTrue(set(candidates[11:15]) <= set(self.dense[:20]))
        self.assertTrue(set(candidates[15:19]) <= set(self.dense[20:100]))
        self.assertTrue(set(candidates[19:23]) <= set(hybrid[:100]) - set(self.dense[:200]))
        self.assertTrue(set(candidates[23:27]) <= set(hybrid[:100]) & set(self.dense[:200]))
        self.assertTrue(set(candidates[27:29]) <= set(hybrid[100:200]) | set(self.dense[100:200]))
        self.assertTrue(set(candidates[29:31]) <= set(hybrid[200:500]) | set(self.dense[200:500]))

    def test_overlapping_sources_fill_group_from_deeper_eligible_ranks(self):
        for count in (31, 23, 15):
            self.config["stage2"]["negative_count"] = count
            candidates, fallbacks = sample_stage2(self.data, 0, 1, self.config, self.dense, self.dense,
                                                 self.dense[:20], self.dense)
            self.assertEqual((len(candidates), len(set(candidates))), (count + 1, count + 1))
            self.assertGreater(fallbacks, 0)

    def test_validation_intervals_keep_optimizer_batch_boundaries(self):
        self.assertEqual(self.config["training"]["epochs"], 6)
        plan = interval_plan(18_000, 32, 6)
        self.assertEqual(plan[:2], [(1, 8992), (1, 18_000)])
        self.assertEqual((len(plan), plan[-1]), (12, (6, 18_000)))

    def test_full_pilot_uses_same_sampling_and_stops_at_half_epoch(self):
        config = load_config(ROOT / "configs/contriever_maxsim_stage2_full.json")
        self.assertEqual(config["stage2"], self.config["stage2"])
        self.assertEqual(config["training_seed"], self.config["training_seed"])
        training = config["training"]
        plan = interval_plan(18_000, training["effective_batch"], training["epochs"],
                             max_updates=training["max_updates"], extra_eval_updates=training["extra_eval_updates"])
        self.assertEqual(plan, [(1, 3200), (1, 8992)])

    def test_padded_cache_restores_catalog_order_and_masks(self):
        rows = [([1, 3, 5, 7, 9], [1, 0, 0, 0, 1]), ([2, 4], [1, 0]),
                ([6, 8, 10], [1, 0, 1])]
        tokens = Tokens.__new__(Tokens)
        tokens.pad_id = 0

        def encode(batch, dtype, *, pooled):
            # A nonzero pad-token embedding distinguishes encoder padding from cache padding.
            ids, _, valid = batch
            return torch.stack((ids, 2 * ids + 1), dim=-1).to(dtype), valid, None

        model = SimpleNamespace(projection=SimpleNamespace(out_features=2), encode=encode)
        expected_vectors = torch.tensor([
            [[1, 3], [3, 7], [5, 11], [7, 15], [9, 19]],
            [[2, 5], [4, 9], [0, 1], [0, 0], [0, 0]],
            [[6, 13], [8, 17], [10, 21], [0, 0], [0, 0]],
        ], dtype=torch.float16)
        expected_mask = torch.tensor([[False, True, True, True, False],
                                      [False, True, False, False, False],
                                      [False, True, False, False, False]])
        placements = [("cpu", "cpu")]
        if torch.cuda.is_available():
            placements.extend([("cuda", "cuda"), ("cuda", "cpu")])
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            for compute, storage in placements:
                with self.subTest(compute=compute, storage=storage):
                    vectors, mask = encode_padded(model, tokens, rows, 5, 2, torch.device(compute),
                                                  torch.device(storage), torch.float32, torch.float16)
                    torch.testing.assert_close(vectors.cpu(), expected_vectors, atol=0, rtol=0)
                    torch.testing.assert_close(mask.cpu(), expected_mask)
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
