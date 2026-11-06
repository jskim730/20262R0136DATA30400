"""Actual PEFT/tiny BERT on synthetic text only. No Hub or review text output."""

from copy import deepcopy
from dataclasses import replace
import json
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
from transformers import BertConfig, BertModel, BertTokenizerFast

from review_matching.encoding import EncoderConfig, TextEncoder
from review_matching.encoder_data import file_sha256
from review_matching.lora_model import CategoryTree, ConditionalCategoryHead, load_model, retrieval_scores, listwise_loss
from review_matching.lora_data import TrainingData, TokenStore
from review_matching.lora_training import (batch_loss, optimizer_for, scheduler_for, save_state, restore_state,
    capture_rng, restore_rng, gradient_norm, evaluate, run_training, evaluate_outer, export_embeddings,
    read_category_head_init)
from review_matching.paths import PROJECT_ROOT


class SyntheticData:
    def __init__(self, config):
        self.config = config
        self.tree = CategoryTree([("A", "a", "same", "x"), ("A", "a", "same", "y"),
                                  ("B", "b", "same", "x"), ("B", "c", "other", "z")])
        self.catalog = [{"item_id": f"p{i}", "title": f"{'red' if i % 2 else 'blue'} box {i}",
                         "store": "", "features": "small metal", "description": ""} for i in range(20)]
        self.queries = [{"query_id": f"q{i}", "item_id": f"p{i}",
                         "reviews": [{"text": f"{'red' if i % 2 else 'blue'} box {j}"} for j in range(5)],
                         "category_path": " > ".join(self.tree.paths[i % 4])} for i in range(12)]
        self.gold = np.arange(12)
        self.splits = {"train": list(range(8)), "valid": [8, 9], "test": [10, 11]}
        self.identity = "synthetic-v1"
        self.train_position = {q: q for q in self.splits["train"]}
        self.categories = self.tree.labels([r["category_path"] for r in self.queries[:8]]).numpy()
        self.pools = {name: np.asarray([np.arange(10) for _ in range(8)]) for name in ("dense", "bm25")}
        self.manifest = {"sources": {"catalog": "synthetic", "train_gold": "synthetic"}}

    sample = TrainingData.sample
    _fill = TrainingData._fill


class LoRATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        (PROJECT_ROOT / "tmp").mkdir(exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tmp")
        cls.root = Path(cls.temp.name)
        model_dir = cls.root / "tiny"
        model_dir.mkdir()
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "passage", ":", "title",
                 "features", "red", "blue", "box", "small", "metal", *map(str, range(20))]
        (model_dir / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        tokenizer = BertTokenizerFast(vocab_file=str(model_dir / "vocab.txt"))
        tokenizer.save_pretrained(model_dir)
        torch.manual_seed(12)
        BertModel(BertConfig(vocab_size=len(vocab), hidden_size=24, num_hidden_layers=2,
                  num_attention_heads=4, intermediate_size=32, max_position_embeddings=64)).save_pretrained(model_dir)
        cls.encoder = EncoderConfig(str(model_dir), "mean", "query: ", "passage: ", device="cpu",
                                     max_length=32, attention_implementation="sdpa")
        cls.config = json.loads((PROJECT_ROOT / "configs/lora_e5_large.json").read_text())
        cls.config["category"].update(hidden_dim=16, dropout=0.1)
        cls.config["lora"].update(r=2, lora_alpha=4)
        cls.config["training"].update(device="cpu", precision="float32", epochs=2, effective_batch_queries=4,
                                      microbatch_queries=2, cpu_threads=2, checkpoint_every_steps=1)
        cls.config["evaluation"].update(encode_batch_size=16, query_batch_size=2)
        cls.config["smoke"].update(train_queries=8, valid_queries=2, epochs=2)
        cls.config["encoder_config"] = str(cls.root / "encoder.json")
        Path(cls.config["encoder_config"]).write_text(json.dumps(cls.encoder.to_dict()))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def build(self, enabled=True):
        cfg = deepcopy(self.config)
        cfg["category"]["enabled"] = enabled
        data = SyntheticData(cfg)
        model = load_model(self.encoder, cfg, data.tree, self.root / "cache")
        tokens = TokenStore(model.encoder.tokenizer, data, self.encoder, 16)
        return model, tokens, data

    def test_full_prefix_ids_and_masks(self):
        tree = SyntheticData(self.config).tree
        self.assertEqual([len(level) for level in tree.levels], [2, 3, 3, 4])
        head = ConditionalCategoryHead(24, tree, 16, 0.)
        labels = tree.labels(tree.paths)
        reviews = torch.randn(4, 5, 24, requires_grad=True)
        loss, levels = head(reviews, labels)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(levels[2]), 0.)  # all third-depth branches are singletons
        loss.backward()
        self.assertTrue((reviews.grad.abs().sum(-1) > 0).all())
        # A target outside its true parent must be caught before masked softmax.
        bad = labels.clone()
        bad[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "Target child"):
            head(reviews, bad)

    def test_top2_matches_reference_and_gradients(self):
        reviews = torch.randn(3, 5, 12, requires_grad=True)
        products = torch.randn(3, 8, 12, requires_grad=True)
        expected = torch.einsum("brd,bkd->brk", reviews, products).sort(dim=1, descending=True).values[:, :2].mean(1)
        actual = retrieval_scores(reviews, products, "top2")
        torch.testing.assert_close(actual, expected)
        loss = listwise_loss(actual, 0.02)
        loss.backward()
        self.assertGreater(float(reviews.grad.abs().sum()), 0)
        self.assertGreater(float(products.grad.abs().sum()), 0)
        for i in range(3):
            torch.testing.assert_close(actual[i], retrieval_scores(reviews[i:i+1], products[i], "top2")[0])

    def test_sampling_is_unique_deterministic_and_train_only(self):
        data = SyntheticData(self.config)
        a = data.sample(2, 0)
        self.assertEqual(len(a), 8)
        self.assertEqual(len(set(a)), 8)
        self.assertEqual(a[0], 2)
        self.assertEqual(a, data.sample(2, 0))
        self.assertNotEqual(a, data.sample(2, 1))
        with self.assertRaises(KeyError):
            data.sample(8, 0)

    def test_lora_ranking_and_auxiliary_gradients_and_frozen_base(self):
        for enabled in (True, False):
            with self.subTest(category=enabled):
                model, tokens, data = self.build(enabled)
                frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
                optimizer = optimizer_for(model, model.config)
                for step in range(2):
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    loss, ranking, category, _ = batch_loss(model, tokens, data, [0, 1], 0, torch.float32)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertGreater(gradient_norm(model, "encoder."), 0.)
                    if enabled:
                        self.assertGreater(gradient_norm(model, "category."), 0.)
                    optimizer.step()
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        torch.testing.assert_close(param, frozen[name], rtol=0, atol=0)
                if enabled:
                    model.zero_grad(set_to_none=True)
                    _, _, cat, _ = batch_loss(model, tokens, data, [0, 1], 0, torch.float32)
                    cat.backward()
                    self.assertGreater(gradient_norm(model, "encoder."), 0.)

    def test_checkpoint_restores_next_update_exactly(self):
        torch.manual_seed(42)
        model, tokens, data = self.build()
        optimizer = optimizer_for(model, model.config)
        scheduler = scheduler_for(optimizer, 8, 0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        def update():
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, *_ = batch_loss(model, tokens, data, [0, 1], 1, torch.float32)
            loss.backward()
            optimizer.step()
            scheduler.step()
            return float(loss)
        update()
        checkpoint = self.root / "resume.pt"
        save_state(checkpoint, model, optimizer, scheduler, scaler, {"identity": "unit", "epoch": 0, "next_position": 2})
        expected_loss = update()
        expected = model.trainable_state()
        restore_state(checkpoint, model, optimizer, scheduler, scaler, "unit")
        self.assertEqual(expected_loss, update())
        for name, value in model.trainable_state().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "identity"):
            restore_state(checkpoint, model, optimizer, scheduler, scaler, "different")

    def test_nonzero_adapter_save_reload(self):
        from peft import PeftModel
        model, tokens, data = self.build()
        optimizer = optimizer_for(model, model.config)
        loss, *_ = batch_loss(model, tokens, data, [0, 1], 0, torch.float32)
        loss.backward()
        optimizer.step()
        model.eval()
        batch = tokens.pad(tokens.reviews[:5], torch.device("cpu"))
        with torch.no_grad():
            expected = model.encoder(batch)
        folder = self.root / "adapter_roundtrip"
        model.encoder.backbone.save_pretrained(folder)
        encoder = TextEncoder.load(self.encoder, self.root / "cache")
        encoder.backbone = PeftModel.from_pretrained(encoder.backbone, folder)
        encoder.eval()
        with torch.no_grad():
            torch.testing.assert_close(encoder(batch), expected, atol=0, rtol=0)

    def test_full_training_resume_and_export_adapter(self):
        root = self.root / "runs"
        root.mkdir(exist_ok=True)
        cfg = deepcopy(self.config)
        data = SyntheticData(cfg)
        original_batch = batch_loss
        def fail_second_update(model, tokens, data, queries, epoch, dtype):
            if set(queries).issubset(set(np.random.default_rng(cfg["seed"]).permutation(8)[4:])):
                raise RuntimeError("synthetic interruption")
            return original_batch(model, tokens, data, queries, epoch, dtype)
        with patch("review_matching.lora_training.TrainingData", return_value=data), \
             patch("review_matching.lora_training.project_path", return_value=root):
            complete = run_training(cfg, "complete", smoke=True)
            self.assertEqual(complete["status"], "complete")
            with patch("review_matching.lora_training.batch_loss", side_effect=fail_second_update):
                with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                    run_training(cfg, "interrupted", smoke=True)
            resumed = run_training(cfg, "interrupted", smoke=True, resume=True)
            self.assertEqual(resumed["best_epoch"], complete["best_epoch"])
            a = torch.load(root / "complete/last.pt", weights_only=False)
            b = torch.load(root / "interrupted/last.pt", weights_only=False)
            self.assertEqual(a["step"], b["step"])
            for name in a["model"]:
                torch.testing.assert_close(a["model"][name], b["model"][name], atol=0, rtol=0)
            self.assertTrue((root / "complete/adapter/adapter_model.safetensors").is_file())
            report = evaluate_outer("complete")
            self.assertEqual(report["fitted"]["queries"], 2)
            self.assertEqual(report, evaluate_outer("complete"))
            with self.assertRaisesRegex(ValueError, "Smoke"):
                export_embeddings("complete", "invalid_export")
            cfg["training"]["checkpoint_every_steps"] = 100
            def fail_first_validation(model, tokens, data, queries, dtype, phase):
                if phase == "valid":
                    raise RuntimeError("synthetic validation interruption")
                return evaluate(model, tokens, data, queries, dtype, phase)
            with patch("review_matching.lora_training.evaluate", side_effect=fail_first_validation):
                with self.assertRaisesRegex(RuntimeError, "synthetic validation interruption"):
                    run_training(cfg, "full", smoke=False)
            saved = torch.load(root / "full/last.pt", weights_only=False)
            self.assertEqual(saved["next_position"], len(data.splits["train"]))
            run_training(cfg, "full", smoke=False, resume=True)
            with patch("review_matching.lora_training.current_data_identity", return_value={"synthetic": True}), \
                 patch("review_matching.lora_training.load_source", return_value=(data.queries[:2], "synthetic-test")):
                exported = export_embeddings("full", "exported")
            self.assertEqual(exported["status"], "complete")
            for name, count in (("train_gold", 12), ("test_queries", 2)):
                vectors = np.load(root / "exported" / name / "reviews.npy")
                self.assertEqual(vectors.shape, (count, 5, 24))
                np.testing.assert_allclose(np.linalg.norm(vectors, axis=-1), 1., atol=1e-6)

    def test_pretrained_head_initialized_once_and_restored_on_resume(self):
        cfg = deepcopy(self.config)
        cfg["smoke"]["epochs"] = 1
        data = SyntheticData(cfg)
        options = cfg["category"]
        head = ConditionalCategoryHead(24, data.tree, options["hidden_dim"], options["dropout"], options["level_weights"])
        with torch.no_grad():
            head.trunk[0].bias.fill_(0.25)
        folder = self.root / "pretrained_head"
        folder.mkdir()
        checkpoint = folder / "category_head.pt"
        torch.save(head.state_dict(), checkpoint)
        summary = {"status": "complete", "run_id": "pretrained_head", "best_epoch": 4,
                   "best_validation": {"loss": 0.6}, "prepared_identity": data.identity,
                   "split": cfg["split"], "category_settings": options,
                   "category_classes": [len(level) for level in data.tree.levels],
                   "category_head_code_sha256": file_sha256(PROJECT_ROOT / "src/review_matching/lora_model.py"),
                   "frozen_encoder": {"model_id": self.encoder.model_id, "revision": self.encoder.revision},
                   "artifact_sha256": {checkpoint.name: file_sha256(checkpoint)}}
        summary_path = folder / "summary.json"
        summary_path.write_text(json.dumps({**summary, "prepared_identity": "other-fold"}))
        with self.assertRaisesRegex(ValueError, "different prepared split"):
            read_category_head_init(folder, cfg, data)
        summary_path.write_text(json.dumps(summary))

        root = self.root / "warm_runs"
        with patch("review_matching.lora_training.TrainingData", return_value=data), \
             patch("review_matching.lora_training.project_path", return_value=root):
            with patch("review_matching.lora_training.batch_loss", side_effect=RuntimeError("stop after init")):
                with self.assertRaisesRegex(RuntimeError, "stop after init"):
                    run_training(cfg, "warm", category_head_init_dir=folder)
            last = root / "warm/last.pt"
            initial = torch.load(last, weights_only=False)
            self.assertEqual(initial["step"], 0)
            self.assertEqual(initial["optimizer"]["state"], {})
            for name, param in head.named_parameters():
                torch.testing.assert_close(initial["model"]["category." + name], param, atol=0, rtol=0)
            with patch("review_matching.lora_training.read_category_head_init", side_effect=AssertionError("reopened init")):
                completed = run_training(cfg, "warm", resume=True)
                evaluated = evaluate_outer("warm")
            self.assertEqual(completed["category_head_init"]["checkpoint_sha256"], file_sha256(checkpoint))
            self.assertEqual(evaluated["fitted"]["queries"], 2)
            fitted = torch.load(last, weights_only=False)
            self.assertFalse(torch.equal(fitted["model"]["category.trunk.0.bias"],
                                         initial["model"]["category.trunk.0.bias"]))

    def test_frozen_full_reference_reused_after_interrupted_run(self):
        cfg = deepcopy(self.config)
        cfg["training"]["epochs"] = 1
        data = SyntheticData(cfg)
        root = self.root / "reference_runs"
        with patch("review_matching.lora_training.TrainingData", return_value=data), \
             patch("review_matching.lora_training.project_path", return_value=root):
            with patch("review_matching.lora_training.batch_loss", side_effect=RuntimeError("stop after frozen")):
                with self.assertRaisesRegex(RuntimeError, "stop after frozen"):
                    run_training(cfg, "source", smoke=False)
            source = root / "source"
            self.assertFalse((source / "artifacts.json").exists())
            faster = deepcopy(cfg)
            faster["training"].update(microbatch_queries=4, encode_chunk_size=32)
            faster["evaluation"]["frozen_baseline_run_id"] = "source"

            def check_phase(model, tokens, data, queries, dtype, phase):
                self.assertEqual(phase, "valid")
                return evaluate(model, tokens, data, queries, dtype, phase)

            with patch("review_matching.lora_training.evaluate", side_effect=check_phase):
                result = run_training(faster, "reuse", smoke=False)
                self.assertEqual(result["status"], "complete")
                with self.assertRaisesRegex(ValueError, "validation queries"):
                    run_training(faster, "wrong_scope", smoke=True)
            target = root / "reuse"
            np.testing.assert_array_equal(np.load(source / "frozen_valid_ranks.npy"),
                                          np.load(target / "frozen_valid_ranks.npy"))
            reference = json.loads((target / "frozen_valid.json").read_text())
            self.assertEqual(reference["reused_from"], "source")
            self.assertEqual(reference["seconds"], 0.0)


if __name__ == "__main__":
    unittest.main()
