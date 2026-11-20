"""Check masking and scoring against a direct reference, plus packaged CPU resume."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import BertConfig, BertModel, BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_matching.dense_experiment import read_json, write_json
from review_matching.encoder_data import file_sha256
from review_matching.maxsim import maxsim_scores, top3_reviews
from review_matching.maxsim_experiment import atomic_npz, candidate_ranks, run


class MaxSimTests(unittest.TestCase):
    def test_negative_matches_padding_and_review_length(self):
        query = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.], [1., 0.], [0., 1.]])
        lengths = [2, 1, 1, 1, 1]
        products = torch.tensor([[[-1., 0.], [0., 0.]], [[0., -1.], [1., 0.]]])
        mask = torch.tensor([[True, False], [True, True]])
        actual = maxsim_scores(query, lengths, products, mask)
        expected = torch.stack([torch.stack([
            (review @ product[valid].T).max(dim=-1).values.mean()
            for review in query.split(lengths)]) for product, valid in zip(products, mask)])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(top3_reviews(actual), torch.tensor([-1. / 6., 5. / 6.]))

    def test_candidate_misses_and_catalog_ties(self):
        scores = np.ones((2, 3), dtype=np.float32)
        products = np.array([[6, 3, 8], [6, 3, 8]])
        np.testing.assert_array_equal(candidate_ranks(scores, products, np.array([6, 4])), [2, 4])

    def test_packaged_encoder_and_partial_resume(self):
        with TemporaryDirectory(dir=ROOT / "runs", prefix="maxsim_test_") as folder:
            root = Path(folder)
            for subdir in ("input", "configs", "model"):
                (root / subdir).mkdir()
            config = {**read_json(ROOT / "configs/maxsim_colab.json"), "candidate_count": 10,
                      "checkpoint_queries": 1, "score_products_batch": 2, "encoder_batch": 2,
                      "cpu_threads": 1, "pilot_queries": 1, "bootstrap_samples": 100}
            write_json(root / "configs/maxsim_colab.json", config)
            vocab = root / "vocab.txt"
            vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "passage", ":",
                                        "title", "phone", "audio", "cable", "review"]), encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            tokenizer.save_pretrained(root / "model")
            torch.manual_seed(42)
            model = BertModel(BertConfig(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16,
                                         num_hidden_layers=1, num_attention_heads=2))
            model.save_pretrained(root / "model")
            adapter = get_peft_model(model, LoraConfig(r=2, target_modules=["query", "value"]))
            for name, parameter in adapter.named_parameters():
                if "lora_B" in name:
                    torch.nn.init.normal_(parameter, std=0.01)
            adapter.save_pretrained(root / "input/adapter")
            write_json(root / "input/encoder_config.json", {
                "model_id": str(root / "model"), "pooling": "mean", "query_prefix": "query: ",
                "passage_prefix": "passage: ", "max_length": 16, "product_fields": ["title"]})
            products = ["audio", "phone cable", "phone " * 20, *["cable"] * 7]
            write_json(root / "input/products.json", [{"title": text} for text in products])
            queries = [{"reviews": [{"text": text} for text in ("phone", "cable", "review " * 20,
                                                                 "audio", "audio cable")]}] * 2
            write_json(root / "input/queries.json", queries)
            atomic_npz(root / "input/candidates.npz", candidates=np.tile(np.arange(10), (2, 1)),
                       dense=np.tile(np.linspace(.5, .1, 10), (2, 1)), dense_ranks=[1, 20],
                       product_rows=np.arange(10), query_rows=[12, 26], gold=[0, 20])
            write_json(root / "maxsim_manifest.json", {"schema_version": 1, "provenance": {"dimension": 8},
                       "counts": {"valid": 1, "outer": 1, "pilot": 1, "products": 10, "candidates": 10},
                       "sha256": {p.relative_to(root).as_posix(): file_sha256(p)
                                  for sub in ("input", "configs") for p in (root / sub).rglob("*") if p.is_file()}})
            output = root / "out"
            args = root, output, root / "work", root / "cache", "full", "cpu"
            summary = run(*args)
            self.assertEqual(summary["splits"]["outer"]["candidate_recall"], 0.)
            self.assertEqual(summary["splits"]["outer"]["metrics"]["maxsim"]["recall@10"], 0.)
            self.assertEqual(summary["segments"][0]["truncated_reviews"], 2)
            self.assertEqual(summary["segments"][0]["products"]["truncated_texts"], 1)
            checkpoint = output / "scores_checkpoint.npz"
            with np.load(checkpoint, allow_pickle=False) as source:
                saved = dict(source.items())
            expected = saved["scores"].copy()
            saved["scores"][:, 1] = np.nan
            saved["completed"] = 1
            atomic_npz(checkpoint, **saved)
            resumed = run(*args)
            self.assertEqual(resumed["segments"][-1]["from_query"], 1)
            with np.load(checkpoint, allow_pickle=False) as source:
                np.testing.assert_allclose(source["scores"], expected, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
