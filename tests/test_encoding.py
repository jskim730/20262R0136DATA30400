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


if __name__ == "__main__":
    unittest.main()
