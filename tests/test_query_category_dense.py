"""Offline real tiny BERT/PEFT inference, dense rank arithmetic and cache resume."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import BertConfig, BertModel, BertTokenizerFast

from review_matching import query_category_dense as dc
from review_matching.encoding import EncoderConfig, TextEncoder
from review_matching.lora_model import CategoryTree, ConditionalCategoryHead

ROOT = Path(__file__).resolve().parents[1]


class DenseCategoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        (ROOT / "tmp").mkdir(exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=ROOT / "tmp")
        cls.root = Path(cls.temp.name)
        model_dir = cls.root / "tiny_bert"
        model_dir.mkdir()
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "passage", "product", "category",
                 ":", ">", "red", "blue", "box", "chair", "small", "metal", "a", "b", "x", "y", "z", *map(str, range(32))]
        (model_dir / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        BertTokenizerFast(vocab_file=str(model_dir / "vocab.txt")).save_pretrained(model_dir)
        torch.manual_seed(42)
        BertModel(BertConfig(vocab_size=len(vocab), hidden_size=24, num_hidden_layers=1,
                  num_attention_heads=4, intermediate_size=32, max_position_embeddings=64)).save_pretrained(model_dir)
        bundle = cls.root / "bundle"
        (bundle / "input/adapter").mkdir(parents=True)
        (bundle / "configs").mkdir()
        cls.config = dc.read_json(ROOT / "configs/query_category_dense_colab.json")
        cls.config.update(max_length=32, precision="float32", encode_batch=4, query_chunk=2,
                          ranking_batch=2, cpu_threads=2, mix_weights=[0.25], bootstrap_samples=100,
                          smoke_queries_per_split=2)
        settings = EncoderConfig(str(model_dir), "mean", "query: ", "passage: ", revision="synthetic-v1",
                                 max_length=32, device="cpu", batch_size=4, attention_implementation="eager")
        encoder = TextEncoder.load(settings, cls.root / "cache")
        encoder.backbone = get_peft_model(encoder.backbone, LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION, r=2, lora_alpha=4, lora_dropout=0.05, target_modules=["query", "value"]))
        encoder.backbone.save_pretrained(bundle / "input/adapter", safe_serialization=True)
        encoder.eval()
        tree = CategoryTree([("A", "a", "x", "box"), ("A", "a", "x", "chair"),
                             ("B", "b", "y", "box"), ("B", "b", "z", "chair")])
        queries = [{"query_id": f"q{i}", "reviews": [f"{'red' if i % 2 else 'blue'} small box {i} {j}" for j in range(5)]}
                   for i in range(8)]
        vectors, _ = encoder.encode([r for q in queries for r in q["reviews"]], "query")
        reviews = vectors.reshape(8, 5, -1)
        products, _ = encoder.encode([f"small {'box' if i % 2 else 'chair'} {i}" for i in range(24)], "passage")
        head_config = {"hidden_dim": 12, "dropout": 0.1, "level_weights": [1, 1, 1, 1]}
        head = ConditionalCategoryHead(24, tree, **head_config)
        torch.save(head.state_dict(), bundle / "input/category_head.pt")
        gold = np.arange(8)
        labels = tree.labels([tree.paths[i % 4] for i in range(8)]).numpy()
        for name, values in {
            "queries.json": queries, "catalog_ids.json": [f"p{i}" for i in range(24)],
            "taxonomy.json": tree.description(), "encoder_config.json": settings.to_dict(),
            "head_config.json": head_config, "splits.json": {"calibration": [0, 1, 2, 3], "evaluation": [4, 5, 6, 7]},
        }.items():
            dc.write_json(bundle / "input" / name, values)
        dc.write_json(bundle / "configs/query_category_dense_colab.json", cls.config)
        dc.save_array(bundle / "input/products.npy", products)
        dc.save_array(bundle / "input/cached_reviews.npy", reviews)
        dc.save_array(bundle / "input/reference_ranks.npy", dc.top3_ranks(torch.from_numpy(products), reviews, gold, 2))
        np.savez_compressed(bundle / "input/targets.npz", gold=gold, labels=labels, source_rows=np.arange(8))
        dc.write_json(bundle / "input_manifest.json", {"schema_version": "dense-query-category-v1", "query_count": 8,
                      "catalog_count": 24, "split_sizes": {"calibration": 4, "evaluation": 4},
                      "sha256": {p.relative_to(bundle).as_posix(): dc.sha256(p) for p in bundle.rglob("*") if p.is_file()}})
        cls.data = dc.DenseCategoryInputs(bundle)
        cls.output = cls.root / "run"
        with redirect_stdout(io.StringIO()):
            cls.report = dc.run_dense_category(cls.data, cls.config, cls.output, cls.root / "cache", "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.data.products._mmap.close()
        cls.data.cached_reviews._mmap.close()
        cls.temp.cleanup()

    def test_top3_full_catalog_ranks_match_independent_numpy_and_ties(self):
        rng = np.random.default_rng(9)
        products = rng.normal(size=(12, 7)).astype(np.float32)
        products /= np.linalg.norm(products, axis=-1, keepdims=True)
        products[3] = products[0]
        reviews = rng.normal(size=(3, 5, 7)).astype(np.float32)
        reviews /= np.linalg.norm(reviews, axis=-1, keepdims=True)
        gold = np.asarray([0, 3, 7])
        actual = dc.top3_ranks(torch.from_numpy(products), reviews, gold, 2)
        scores = np.sort(reviews @ products.T, axis=1)[:, -3:].mean(1)
        expected = [int(np.flatnonzero(np.lexsort((np.arange(len(products)), -score)) == target)[0] + 1)
                    for score, target in zip(scores, gold)]
        np.testing.assert_array_equal(actual, expected)

    def test_mixture_broadcast_normalization_and_zero_weight(self):
        reviews = np.tile(np.array([1., 0.], dtype=np.float32), (3, 5, 1))
        categories = np.tile(np.array([0., 1.], dtype=np.float32), (3, 1))
        values = dc.mix_reviews(reviews, categories, 0.25)
        self.assertEqual(values.shape, (3, 5, 2))
        np.testing.assert_allclose(values[0, 0], np.array([0.75, 0.25]) / np.linalg.norm([0.75, 0.25]), atol=1e-7)
        dc.check_vectors(values)
        np.testing.assert_array_equal(dc.mix_reviews(reviews, categories, 0), reviews)
        with self.assertRaises(ValueError):
            dc.mix_reviews(reviews, -reviews[:, 0], 0.5)

    def test_real_frozen_peft_inference_and_all_conditions(self):
        encoder = dc.load_encoder(self.data, self.config, torch.device("cpu"), self.root / "cache")
        self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
        self.assertEqual(self.report["split_sizes"], {"calibration": 4, "evaluation": 4})
        self.assertGreater(self.report["cached_baseline_drift"]["minimum_review_cosine"], 0.99999)
        self.assertIn("oracle_text_d4", self.report["metrics"]["evaluation"])
        self.assertIn("predicted_mix_d2_w0.25_gate0.8", self.report["metrics"]["evaluation"])
        self.assertIn("shuffled_text_d4", self.report["metrics"]["evaluation"])
        for path in (self.output / "embeddings").glob("*.npy"):
            dc.check_vectors(np.load(path, allow_pickle=False), (8, 5, 24))
        with np.load(self.output / "all_ranks.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["source_rows"], np.arange(8))
            for name in self.report["specifications"]:
                self.assertTrue(np.all(saved[name] >= 1))

    def test_partial_encoding_resume_matches_uninterrupted(self):
        encoder = dc.load_encoder(self.data, self.config, torch.device("cpu"), self.root / "cache")
        rows = np.arange(8)
        full = self.root / "cache_full"
        interrupted = self.root / "cache_interrupted"
        full.mkdir()
        interrupted.mkdir()
        with redirect_stdout(io.StringIO()):
            expected = dc.encode_condition(encoder, self.data, rows, self.config, torch.float32, full, "baseline", None, "test")
        original = dc.encode_texts
        calls = 0
        class StopRun(Exception):
            pass
        def stop(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise StopRun()
            return original(*args, **kwargs)
        with redirect_stdout(io.StringIO()), patch.object(dc, "encode_texts", side_effect=stop), self.assertRaises(StopRun):
            dc.encode_condition(encoder, self.data, rows, self.config, torch.float32, interrupted, "baseline", None, "test")
        self.assertEqual(dc.read_json(interrupted / "embeddings/baseline.progress.json")["completed_queries"], 2)
        with redirect_stdout(io.StringIO()):
            actual = dc.encode_condition(encoder, self.data, rows, self.config, torch.float32, interrupted, "baseline", None, "test")
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(dc.read_json(full / "embeddings/baseline.json")["tokens_before_truncation"],
                         dc.read_json(interrupted / "embeddings/baseline.json")["tokens_before_truncation"])

    def test_complete_resume_skips_encoder_and_changed_settings_are_rejected(self):
        with patch.object(dc, "load_encoder", side_effect=AssertionError("should skip")):
            actual = dc.run_dense_category(self.data, self.config, self.output, self.root / "cache", "cpu", resume=True)
        self.assertEqual(actual["identity"], self.report["identity"])
        changed = deepcopy(self.config)
        changed["mix_weights"] = [0.5]
        with self.assertRaises(ValueError):
            dc.run_dense_category(self.data, changed, self.output, self.root / "cache", "cpu", resume=True)

    def test_prefix_text_truncation_is_counted_and_stays_finite(self):
        encoder = dc.load_encoder(self.data, self.config, torch.device("cpu"), self.root / "cache")
        vectors, stats = dc.encode_texts(encoder, ["Product category: red box\n" + "blue " * 100], 1, torch.float32)
        self.assertEqual(stats["truncated_texts"], 1)
        self.assertGreater(stats["tokens_removed"], 0)
        dc.check_vectors(vectors, (1, 24))

    def test_selection_uses_calibration_only(self):
        ranks = {"baseline": np.array([1, 20, 1, 1]), "new": np.array([1, 2, 50, 50])}
        self.assertEqual(dc.choose_method(ranks, list(ranks), np.array([0, 1])), "new")
        ranks["new"][2:] = 1
        self.assertEqual(dc.choose_method(ranks, list(ranks), np.array([0, 1])), "new")


if __name__ == "__main__":
    unittest.main()
