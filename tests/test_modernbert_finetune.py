"""Regression tests for candidate alignment and ModernBERT experiment state."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import ModernBertConfig, ModernBertForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.category_hierarchy import seed_runtime
from review_matching.contriever_hybrid_kaggle import predict_lambda
from review_matching.contriever_stage2_mining import fusion_rank
from review_matching.modernbert_candidates import rrf_scores, without_gold
from review_matching.modernbert_experiment import train, write_test_results
from review_matching.modernbert_ranking import Features, append_logits, fit_ltr, oof_ltr, order_fusion
from review_matching.modernbert_training import (PairScorer, calibrate_microbatch, probe_microbatch, sample_group,
                                                train_model, update_batch)


class ModernBertTests(unittest.TestCase):
    def test_auto_microbatch_prefers_throughput_and_restores_training_state(self):
        model = torch.nn.Linear(1, 1)
        initial = model.weight.detach().clone()
        rng = torch.random.get_rng_state()
        pairs = SimpleNamespace(train=np.arange(16), query_lengths=np.arange(16))
        settings = {"effective_batch_queries": 16, "microbatch_queries": 4}
        options = {"candidates": [1, 2, 4, 8, 16], "warmup_updates": 1, "timed_updates": 2,
                   "max_memory_fraction": 0.9}
        measured = {1: (50, True), 2: (75, True), 4: (110, True), 8: (100, True), 16: (150, False)}
        seen = []

        def probe(model, pairs, settings, options, stress, representative, seed, device, limit):
            micro = settings["microbatch_queries"]
            rate, fits = measured[micro]
            seen.append((stress.tolist(), [batch.tolist() for batch in representative]))
            torch.rand(3)
            with torch.no_grad():
                model.weight.add_(1)
            self.assertEqual(limit, 2160)
            return {"microbatch_queries": micro, "fits": fits, "pairs_per_second": rate}

        with patch("torch.cuda.mem_get_info", return_value=(2000, 2400)), \
                patch("torch.cuda.memory_reserved", return_value=400), \
                patch("review_matching.modernbert_training.probe_microbatch", side_effect=probe):
            result = calibrate_microbatch(model, pairs, settings, options, 42, torch.device("cuda:0"))
        self.assertEqual(result["microbatch_queries"], 4)
        self.assertTrue(all(batches == seen[0] for batches in seen))
        torch.testing.assert_close(model.weight, initial, rtol=0, atol=0)
        torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)

    def test_probe_allocates_optimizer_before_max_length_and_skips_oom(self):
        model = torch.nn.Linear(1, 1)
        settings = {"microbatch_queries": 4, "group_size": 8}
        options = {"warmup_updates": 1, "timed_updates": 2}
        span = np.arange(16)
        passed = []

        def update(*args, **kwargs):
            passed.append(kwargs.get("pad_to_limit", False))
            if kwargs.get("pad_to_limit"):
                raise torch.cuda.OutOfMemoryError("mocked")

        with patch("review_matching.modernbert_training.optimization", return_value=(None, None)), \
                patch("review_matching.modernbert_training.update_batch", side_effect=update), \
                patch("torch.cuda.reset_peak_memory_stats"), patch("torch.cuda.empty_cache") as empty:
            result = probe_microbatch(model, None, settings, options, span, [span] * 3, 42,
                                      torch.device("cuda:0"), 1000)
        self.assertEqual(passed, [False, True])
        self.assertEqual(result, {"microbatch_queries": 4, "fits": False, "oom": True})
        empty.assert_called_once()

    def test_resuming_auto_train_reuses_selected_microbatch(self):
        config = {"training": {"precision": "float32", "microbatch_queries": 4}, "seed": 42,
                  "auto_microbatch": {"candidates": [1, 2, 4, 8, 16]}}
        retrieval = SimpleNamespace(identity={"split": "pinned"})
        args = SimpleNamespace(auto_microbatch=True, resume=False, smoke=False)
        calibration = {"microbatch_queries": 8, "trials": []}
        with tempfile.TemporaryDirectory() as directory, \
                patch("review_matching.modernbert_experiment.prepare_train", return_value=(None, None, None, "hash")), \
                patch("review_matching.modernbert_experiment.calibrate_microbatch", return_value=calibration) as tune, \
                patch("review_matching.modernbert_experiment.train_model") as fit:
            output = Path(directory) / "test"
            train(config, args, retrieval, {}, None, torch.device("cuda:0"), output, {})
            args.resume = True
            train(config, args, retrieval, {}, None, torch.device("cuda:0"), output, {})
            self.assertEqual(tune.call_count, 1)
            self.assertEqual([call.args[2]["microbatch_queries"] for call in fit.call_args_list], [8, 8])
            self.assertTrue((output / "microbatch_calibration.json").is_file())

    def test_mining_excludes_only_the_current_gold(self):
        ranks = np.array([[4, 5, 6, 7], [4, 5, 6, 7]])
        actual = without_gold(ranks, [4, 5], 3)
        np.testing.assert_array_equal(actual, [[5, 6, 7], [4, 6, 7]])
        dense, lexical = actual
        fusion = {"constant": 20, "bm25_weight": 0.2}
        rows = fusion_rank(dense, lexical, 20, 0.2)
        score = rrf_scores(rows, dense, lexical, fusion)
        self.assertTrue((np.diff(score) <= 0).all())
        self.assertAlmostEqual(score[0], 1 / 22)

    def test_group_has_a_deep_negative_and_stable_gold_index(self):
        settings = {"negative_buckets": [[1, 10, 3], [11, 30, 2], [31, 100, 1], [101, 200, 1]],
                    "deep_fallback": [201, 500]}
        negatives = np.arange(1, 501)
        group, gold_index = sample_group(negatives, 0, 777, 1, 42, settings)
        np.testing.assert_array_equal(group, sample_group(negatives, 0, 777, 1, 42, settings)[0])
        self.assertEqual(len(np.unique(group)), 8)
        self.assertEqual(group[gold_index], 0)
        self.assertEqual(np.count_nonzero((group >= 101) & (group <= 200)), 1)

    def test_ltr_features_for_requested_ids_preserve_order_and_missing_values(self):
        sources = tuple((np.array([[0, 2]]), np.array([[4, 3]], dtype=np.float32)) for _ in range(4))
        features = Features(sources, 3)
        items, scores = features.batch([0], [np.array([2, 1, 0])])
        np.testing.assert_array_equal(items[0], [2, 1, 0])
        np.testing.assert_array_equal(scores[0][:, 0], [2, 0, 1])
        self.assertTrue(np.isnan(scores[0][1, 1]))
        np.testing.assert_array_equal(order_fusion(items[0], np.ones(3), np.ones(3),
                                                   "standardized", 0.5, 20), items[0])

    def test_score_cache_resumes_fixed_and_ragged_including_empty_rows(self):
        scorer = PairScorer.__new__(PairScorer)
        scorer.settings = {"query_block": 2, "save_every_queries": 1}
        calls = []

        def score(q, i):
            calls.append(len(i))
            return (q * 10 + i).astype(np.float32)

        scorer.score = score
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            rows = np.array([[4, 5], [2, 1], [0, 4]])
            expected = [[4, 5], [12, 11], [20, 24]]
            np.testing.assert_array_equal(scorer.matrix(rows, folder / "fixed.npz", "a"), expected)
            np.testing.assert_array_equal(scorer.matrix(rows, folder / "fixed.npz", "a"), expected)
            self.assertEqual(calls, [4, 2])
            ragged = [np.array([4, 5]), np.array([], dtype=int), np.array([4])]
            self.assertEqual([part.tolist() for part in scorer.ragged(ragged, folder / "ragged.npz", "a")],
                             [[4, 5], [], [24]])
            with self.assertRaises(ValueError):
                scorer.matrix(rows[:, ::-1], folder / "fixed.npz", "a")

    def test_resumed_training_matches_uninterrupted_model(self):
        class Pairs:
            train = np.arange(4)

            def batch(self, indices, settings, epoch, seed, device):
                tokens = torch.tensor([[int(i) + 1, j + 10, 2] for i in indices for j in range(2)])
                return {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}, torch.zeros(
                    len(indices), dtype=torch.long), (0, 0)

        def make_model():
            seed_runtime(42, 1)
            return ModernBertForSequenceClassification(ModernBertConfig(
                vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_labels=1, classifier_dropout=0.2, reference_compile=False,
                pad_token_id=0, bos_token_id=1, eos_token_id=2))

        device = torch.device("cpu")
        settings = {"group_size": 2, "microbatch_queries": 1, "effective_batch_queries": 2, "precision": "float32",
                    "epochs": 1, "learning_rate": 1e-3, "weight_decay": 0.01, "warmup_fraction": 0,
                    "checkpoint_every": 1, "log_every": 1}
        with tempfile.TemporaryDirectory() as base, tempfile.TemporaryDirectory() as interrupted:
            uninterrupted, resumed = Path(base), Path(interrupted)
            first = make_model()
            train_model(first, Pairs(), settings, 42, device, uninterrupted, "same", False)
            second = make_model()

            def stop_second(*args, **kwargs):
                if (resumed / "last.pt").exists():
                    raise InterruptedError
                return update_batch(*args, **kwargs)

            with patch("review_matching.modernbert_training.update_batch", side_effect=stop_second):
                with self.assertRaises(InterruptedError):
                    train_model(second, Pairs(), settings, 42, device, resumed, "same", False)
            third = make_model()
            train_model(third, Pairs(), settings, 42, device, resumed, "same", True)
            for name, reference in first.state_dict().items():
                torch.testing.assert_close(reference, third.state_dict()[name], atol=0, rtol=0)

    def test_out_of_fold_ltr_and_submission_preserve_raw_logits(self):
        n, k = 10, 12
        rows = np.tile(np.arange(k, dtype=np.int32), (n, 1))
        source_scores = np.tile(np.arange(k, 0, -1, dtype=np.float32), (n, 1))
        sources = ((rows, source_scores),) * 4
        logits = source_scores[:, ::-1].copy()
        catalog_ids = [f"i{i}" for i in range(k)]
        query_ids = [f"q{i}" for i in range(n)]
        options = {"seed": 42, "folds": 2, "rounds": 3, "truncation_level": 10, "learning_rate": 0.1,
                   "num_leaves": 4, "min_data_in_leaf": 2, "lambda_l2": 0, "max_bin": 31, "feature_fraction": 1}
        _, features = Features(sources, k).batch(np.arange(n), rows)
        gold = np.full(n, k - 1)
        x = append_logits(features, logits)
        self.assertEqual(len(oof_ltr(rows, x, gold, options, 1)), n)
        baseline = fit_ltr(rows, features, gold, np.arange(n), options, 1)
        added = fit_ltr(rows, x, gold, np.arange(n), options, 1)
        np.testing.assert_array_equal(predict_lambda(baseline, sources, k, n, 3, 1),
                                      predict_lambda(baseline, sources, k, n, 3, 1, top_k=k)[:, :10])
        data = SimpleNamespace(catalog=catalog_ids, catalog_ids=catalog_ids, query_ids=query_ids)
        retrieval = SimpleNamespace(data=data, kaggle={"prediction_batch": 3},
                                    fusion={"constant": 20, "bm25_weight": 0.2})
        winner = {"method": "ce", "weight": 1.0}
        summary = {"reference_queries": n, "checkpoint_sha256": "sha",
                   "confirmation": {"improves_over_lambda": True}}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            result = write_test_results(folder, {"scoring": {"rank_constant": 20}}, retrieval, "source",
                                        [], "id", rows, logits, rows, sources, baseline, added, winner, summary, 1)
            self.assertEqual(result["pairs"], n * k)
            with np.load(folder / "test_scores.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["rows"], rows)
                np.testing.assert_array_equal(archive["logits"], logits)
                self.assertEqual(archive["lambda_features"].shape, (n, k, 16))
            csv = (folder / "modernbert_submission.csv").read_text(encoding="utf-8").splitlines()
            self.assertTrue(csv[1].startswith("q0,i11,i10,"))
            union_folder = folder / "union"
            union_folder.mkdir()
            union_rows = [row[:11 + i % 2] for i, row in enumerate(rows)]
            union_logits = [values[:len(items)] for values, items in zip(logits, union_rows, strict=True)]
            write_test_results(union_folder, {"scoring": {"rank_constant": 20}}, retrieval, "source",
                               [], "id", union_rows, union_logits, rows, sources, baseline, added,
                               {"method": "lambda_union"}, summary, 1)
            with np.load(union_folder / "test_scores.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(np.diff(archive["offsets"]), [len(items) for items in union_rows])
                np.testing.assert_array_equal(archive["logits"], np.concatenate(union_logits))


if __name__ == "__main__":
    unittest.main()
