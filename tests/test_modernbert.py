"""ModernBERT B0: candidate alignment, microbatch calibration and resumable training."""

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
from review_matching.common.io import atomic_npz, file_sha256, write_json
from review_matching.common.runs import seed_runtime
from review_matching.reranker.candidates import Retrieval
from review_matching.reranker.modernbert import train
from review_matching.reranker.training import calibrate_microbatch, probe_microbatch, sample_group, train_model, update_batch


class ModernBertTests(unittest.TestCase):
    def test_development_rrf_snapshot_checks_split_and_preserves_prefix(self):
        retrieval = Retrieval.__new__(Retrieval)
        retrieval.valid = np.array([7, 4])
        retrieval.identity = {"split": "pinned"}
        retrieval.data = SimpleNamespace(catalog=list(range(20)))
        rows = np.array([np.arange(12), np.arange(11, -1, -1)], dtype=np.int32)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / "rrf_rows.npz"
            receipt = {"schema": 1, "depth": 12, "retrieval": retrieval.identity}
            for query_rows in (retrieval.valid, retrieval.valid[::-1]):
                atomic_npz(path, query_rows=query_rows, rows=rows)
                receipt["artifact_sha256"] = {path.name: file_sha256(path)}
                write_json(folder / "summary.json", receipt)
                if np.array_equal(query_rows, retrieval.valid):
                    loaded, _ = retrieval.load_development_rrf(folder, 10)
                    np.testing.assert_array_equal(loaded, rows[:, :10])
                else:
                    with self.assertRaisesRegex(ValueError, "pinned split"):
                        retrieval.load_development_rrf(folder, 10)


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
                patch("review_matching.reranker.training.probe_microbatch", side_effect=probe):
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

        with patch("review_matching.reranker.training.optimization", return_value=(None, None)), \
                patch("review_matching.reranker.training.update_batch", side_effect=update), \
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
                patch("review_matching.reranker.modernbert.prepare_train", return_value=(None, None, None, "hash")), \
                patch("review_matching.reranker.modernbert.calibrate_microbatch", return_value=calibration) as tune, \
                patch("review_matching.reranker.modernbert.train_model") as fit:
            output = Path(directory) / "test"
            train(config, args, retrieval, {}, None, torch.device("cuda:0"), output, {})
            args.resume = True
            train(config, args, retrieval, {}, None, torch.device("cuda:0"), output, {})
            self.assertEqual(tune.call_count, 1)
            self.assertEqual([call.args[2]["microbatch_queries"] for call in fit.call_args_list], [8, 8])
            self.assertTrue((output / "microbatch_calibration.json").is_file())


    def test_group_has_a_deep_negative_and_stable_gold_index(self):
        settings = {"negative_buckets": [[1, 10, 3], [11, 30, 2], [31, 100, 1], [101, 200, 1]],
                    "deep_fallback": [201, 500]}
        negatives = np.arange(1, 501)
        group, gold_index = sample_group(negatives, 0, 777, 1, 42, settings)
        np.testing.assert_array_equal(group, sample_group(negatives, 0, 777, 1, 42, settings)[0])
        self.assertEqual(len(np.unique(group)), 8)
        self.assertEqual(group[gold_index], 0)
        self.assertEqual(np.count_nonzero((group >= 101) & (group <= 200)), 1)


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

            with patch("review_matching.reranker.training.update_batch", side_effect=stop_second):
                with self.assertRaises(InterruptedError):
                    train_model(second, Pairs(), settings, 42, device, resumed, "same", False)
            third = make_model()
            train_model(third, Pairs(), settings, 42, device, resumed, "same", True)
            for name, reference in first.state_dict().items():
                torch.testing.assert_close(reference, third.state_dict()[name], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
