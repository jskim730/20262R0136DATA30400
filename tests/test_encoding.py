"""Real tiny-BERT tests with synthetic text only; no Hub downloads or review outputs."""

from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.retrieval.encoding import EncoderConfig, TextEncoder

import numpy as np
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast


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


    def test_padding_does_not_change_mean_pooling(self):
        model = self.encoder()
        alone, _ = model.encode(["red box"], "query")
        mixed, _ = model.encode(["red box", "small red metal box large box"], "query")
        np.testing.assert_allclose(alone[0], mixed[0], atol=1e-6)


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


if __name__ == "__main__":
    unittest.main()
