"""Real tiny-BERT tests with synthetic text only; no Hub downloads or review outputs."""

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from review_matching.encoder_data import product_text, query_texts, validate_rows
from review_matching.encoding import EncoderConfig, TextEncoder, mean_reviews
from review_matching.encoder_experiment import encode_rows, run_encoding
from review_matching.encoder_gpu import (GPUEncodingConfig, prepare_texts, token_statistics,
    encode_prepared, select_candidate, validate_arrays, run_gpu_encoding, verify_encoder_run,
    tune_bucket, resolve_precision)


class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        model_dir = cls.root / "tiny"
        model_dir.mkdir()
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "passage", ":",
                 "red", "blue", "green", "small", "large", "metal", "box", "wood", "table", "title"]
        vocab_file = model_dir / "vocab.txt"
        vocab_file.write_text("\n".join(vocab), encoding="utf-8")
        tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
        tokenizer.save_pretrained(model_dir)
        model = BertModel(BertConfig(vocab_size=len(vocab), hidden_size=24, num_hidden_layers=1,
                                    num_attention_heads=4, intermediate_size=32,
                                    max_position_embeddings=64))
        model.save_pretrained(model_dir, safe_serialization=True)
        cls.config = EncoderConfig(str(model_dir), "mean", "query: ", "passage: ",
                                   device="cpu", batch_size=2, max_length=16)
        cls.rows = [{"query_id": f"q{i}", "reviews": [{"text": t} for t in texts]}
                    for i, texts in enumerate([
                        ["red box", "small metal box", "red metal", "large box", "box"],
                        ["blue table", "wood table", "large table", "blue wood", "table"]])]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def encoder(self, **changes):
        return TextEncoder.load(replace(self.config, **changes), self.root / "cache")

    def test_preserves_review_order_and_aggregation(self):
        model = self.encoder()
        arrays, ids, stats = encode_rows(model, self.rows, "train_gold")
        self.assertEqual(arrays["reviews"].shape, (2, 5, 24))
        self.assertEqual(arrays["queries"].shape, (2, 24))
        self.assertEqual(ids, ["q0", "q1"])
        self.assertEqual(stats["texts"], 10)
        single, _ = model.encode(["wood table"], "query")
        np.testing.assert_allclose(arrays["reviews"][1, 1], single[0], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(arrays["queries"], axis=1), 1, atol=1e-6)

    def test_padding_does_not_change_mean_pooling(self):
        model = self.encoder()
        alone, _ = model.encode(["red box"], "query")
        mixed, _ = model.encode(["red box", "small red metal box large box"], "query")
        np.testing.assert_allclose(alone[0], mixed[0], atol=1e-6)

    def test_concat_and_actual_token_truncation(self):
        model = self.encoder(query_mode="concat", max_length=10)
        arrays, _, stats = encode_rows(model, self.rows, "test_queries")
        self.assertEqual(set(arrays), {"queries"})
        self.assertEqual(stats["truncated_texts"], 2)
        self.assertGreater(stats["tokens_removed"], 0)
        self.assertTrue(np.isfinite(arrays["queries"]).all())

    def test_forward_backward_and_inference_mode_restore(self):
        for pooling in ("mean", "cls"):
            with self.subTest(pooling=pooling):
                model = self.encoder(pooling=pooling)
                model.train()
                tokens = model.tokenizer(["query: red metal box", "query: blue wood table",
                                          "passage: small red box", "passage: large blue table"],
                                         padding=True, return_tensors="pt")
                vectors = model(tokens)
                loss = torch.nn.functional.cross_entropy(vectors[:2] @ vectors[2:].T, torch.arange(2))
                loss.backward()
                grad = model.backbone.embeddings.word_embeddings.weight.grad
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0)
                weights = model.backbone.embeddings.word_embeddings.weight
                before = weights.detach().clone()
                torch.optim.SGD(model.parameters(), lr=0.01).step()
                self.assertTrue(torch.isfinite(weights).all())
                self.assertFalse(torch.equal(before, weights))
                a, _ = model.encode(["red box"], "query")
                b, _ = model.encode(["red box"], "query")
                np.testing.assert_array_equal(a, b)
                self.assertTrue(model.training)

    def test_product_fields_and_input_validation(self):
        row = {"item_id": "i", "title": "Box", "store": "", "features": "Metal", "description": ""}
        self.assertEqual(product_text(row, self.config.product_fields), "title: Box\nfeatures: Metal")
        validate_rows([row], "catalog")
        validate_rows(self.rows, "train_gold")
        with self.assertRaises(ValueError):
            validate_rows([self.rows[0], self.rows[0]], "train_gold")
        with self.assertRaises(ValueError):
            mean_reviews(torch.zeros(2, 5, 24))
        with self.assertRaises(ValueError):
            replace(self.config, batch_size=0)

    def test_artifact_ids_and_collision_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("review_matching.encoder_experiment.project_path", return_value=Path(directory)), \
                 patch("review_matching.encoder_experiment.load_source", return_value=(self.rows, "synthetic")):
                result = run_encoding(self.config, datasets=("train_gold",), limit=2, run_id="smoke")
                summary = json.loads((result / "summary.json").read_text())
                self.assertEqual(summary["status"], "complete")
                self.assertEqual(np.load(result / "train_gold/reviews.npy").shape, (2, 5, 24))
                self.assertEqual(json.loads((result / "train_gold/ids.json").read_text()), ["q0", "q1"])
                with self.assertRaises(FileExistsError):
                    run_encoding(self.config, datasets=("train_gold",), limit=2, run_id="smoke")

    def test_prepared_tokens_keep_native_truncation_and_statistics(self):
        model = self.encoder()
        texts = ["red box", "small metal box " * 30, "blue table", "wood"]
        features, lengths = prepare_texts(model.tokenizer, texts, "query: ", 16, 2)
        native = model.tokenizer(["query: " + t for t in texts], truncation=True, max_length=16)
        for key in native:
            self.assertEqual(features[key], native[key])
        self.assertEqual(features["input_ids"][1][-1], model.tokenizer.sep_token_id)
        _, old_stats = model.encode(texts, "query")
        self.assertEqual(token_statistics(lengths, 16), old_stats)

    def test_prepared_pairs_keep_segments_and_native_truncation(self):
        tokenizer = self.encoder().tokenizer
        titles = ["red box", "blue table", "metal"]
        bodies = ["metal box " * 20, "", "small table " * 20]
        features, lengths = prepare_texts(tokenizer, titles, "", 16, 2, text_pairs=bodies)
        native = tokenizer(titles, text_pair=bodies, truncation=True, max_length=16)
        self.assertEqual(features, dict(native))
        self.assertEqual((lengths > 16).tolist(), [True, False, True])
        self.assertEqual(features["input_ids"][0][-1], tokenizer.sep_token_id)
        self.assertIn(1, features["token_type_ids"][0])

    def test_bucketed_inference_restores_all_review_positions(self):
        model = self.encoder(attention_implementation="sdpa")
        texts = query_texts(self.rows, "per_review") + ["small metal box " * 30]
        expected, expected_stats = model.encode(texts, "query")
        features, lengths = prepare_texts(model.tokenizer, texts, "query: ", 16, 3)
        options = GPUEncodingConfig(length_buckets=(8, 16), batch_candidates=(2, 4),
                                    progress_every=100)
        schedule = {"8": {"batch_size": 4}, "16": {"batch_size": 2}}
        output = np.empty_like(expected)
        model.train()
        stats = encode_prepared(model, features, lengths, options, schedule, output)
        self.assertTrue(model.training)
        np.testing.assert_allclose(output, expected, atol=1e-6, rtol=0)
        self.assertEqual({key: stats[key] for key in expected_stats}, expected_stats)
        self.assertTrue(0 <= stats["padding_fraction"] < 1)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_batch_selection_uses_throughput_and_rejects_unsafe_candidates(self):
        records = [{"batch_size": 16, "status": "ok", "texts_per_second": 100},
                   {"batch_size": 32, "status": "ok", "texts_per_second": 90},
                   {"batch_size": 64, "status": "memory_limit", "texts_per_second": 200},
                   {"batch_size": 128, "status": "oom"}]
        self.assertEqual(select_candidate(records), 16)
        with self.assertRaises(RuntimeError):
            select_candidate(records[2:])
        with self.assertRaises(ValueError):
            GPUEncodingConfig(length_buckets=(65, 512))

    def test_runtime_oom_retries_without_losing_rows(self):
        from review_matching.encoder_gpu import infer_batch
        model = self.encoder()
        texts = query_texts(self.rows, "per_review")
        features, lengths = prepare_texts(model.tokenizer, texts, "query: ", 16, 3)
        options = GPUEncodingConfig(length_buckets=(8, 16), batch_candidates=(4,))
        schedule = {"8": {"batch_size": 4}, "16": {"batch_size": 4}}
        calls = []

        def intermittent(*args):
            calls.append(1)
            if len(calls) == 1:
                raise torch.cuda.OutOfMemoryError("synthetic OOM")
            return infer_batch(*args)

        expected, _ = model.encode(texts, "query")
        output = np.full_like(expected, np.nan)
        with patch("review_matching.encoder_gpu.infer_batch", side_effect=intermittent):
            encode_prepared(model, features, lengths, options, schedule, output)
        np.testing.assert_allclose(output, expected, atol=1e-6, rtol=0)
        self.assertEqual(schedule["8"]["runtime_oom_reductions"], [2])

    def test_cuda_probe_oom_and_precision_control(self):
        from contextlib import nullcontext
        config = replace(self.config, device="cuda")
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device", return_value=nullcontext()), \
             patch("torch.cuda.is_bf16_supported", return_value=True) as native:
            self.assertEqual(resolve_precision(config), "bfloat16")
            native.assert_called_once_with(including_emulation=False)
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device", return_value=nullcontext()), \
             patch("torch.cuda.is_bf16_supported", return_value=False):
            self.assertEqual(resolve_precision(config), "float32")
        model = self.encoder()
        options = GPUEncodingConfig(batch_candidates=(2, 4), length_buckets=(8, 16))
        safe = {"batch_size": 2, "peak_allocated_bytes": 100, "texts_per_second": 10}
        with patch("torch.cuda.empty_cache"), \
             patch("torch.cuda.mem_get_info", return_value=(1000, 1000)), \
             patch("torch.cuda.memory_allocated", return_value=0), \
             patch("review_matching.encoder_gpu.measure_candidate",
                   side_effect=[safe, torch.cuda.OutOfMemoryError("synthetic")]):
            selected = tune_bucket(model, {}, np.array([0, 1]), 8, options)
        self.assertEqual(selected["batch_size"], 2)
        self.assertEqual(selected["probes"][-1]["status"], "oom")
        self.assertTrue(model.training)

    def test_gpu_run_artifacts_on_synthetic_cpu_model_and_tamper_detection(self):
        from contextlib import ExitStack
        from types import SimpleNamespace
        model = self.encoder()
        options = GPUEncodingConfig(precision="float32", length_buckets=(8, 16),
                                    batch_candidates=(2,))
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(patch("review_matching.encoder_gpu.project_path", return_value=Path(directory)))
            stack.enter_context(patch("review_matching.encoder_gpu.load_source", return_value=(self.rows, "synthetic")))
            stack.enter_context(patch("review_matching.encoder_gpu.TextEncoder.load", return_value=model))
            stack.enter_context(patch("review_matching.encoder_gpu.tune_bucket",
                                      return_value={"batch_size": 2, "probes": []}))
            stack.enter_context(patch("torch.cuda.is_available", return_value=True))
            stack.enter_context(patch("torch.cuda.get_device_properties",
                                      return_value=SimpleNamespace(name="synthetic", total_memory=1000)))
            for name in ("manual_seed_all", "reset_peak_memory_stats", "empty_cache"):
                stack.enter_context(patch("torch.cuda." + name))
            stack.enter_context(patch("torch.cuda.max_memory_allocated", return_value=0))
            config = replace(self.config, device="cuda")
            result = run_gpu_encoding(config, options, ("train_gold",), None, "gpu_synthetic")
            checked = verify_encoder_run(result)
            self.assertTrue(checked["full"])
            self.assertEqual(checked["shapes"]["train_gold"], [2, 5, 24])
            with self.assertRaises(FileExistsError):
                run_gpu_encoding(config, options, ("train_gold",), None, "gpu_synthetic")
            reviews = np.load(result / "train_gold/reviews.npy")
            reviews[0, 0] = 0
            np.save(result / "train_gold/reviews.npy", reviews)
            with self.assertRaises(ValueError):
                verify_encoder_run(result)
            with self.assertRaises(ValueError):
                validate_arrays(result / "train_gold", self.rows, "train_gold", 24, True)


if __name__ == "__main__":
    unittest.main()
