"""Offline review-only input, tiny DeBERTa SSL/backprop, resume and export checks."""

from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from transformers import (BertTokenizerFast, DebertaV2Config, DebertaV2Model,
                          RobertaConfig, RobertaModel, RobertaTokenizerFast)

from review_matching import category_hierarchy as cp
from review_matching import query_category_ssl as qc
from review_matching import query_category_profile as qp


PATHS = [("A", "a", "same", "x"), ("A", "a", "same", "y"),
         ("B", "b", "same", "x"), ("B", "c", "other", "z")]


def make_bundle(root, model_dir):
    root.mkdir()
    (root / "input").mkdir()
    (root / "configs").mkdir()
    config = cp.read_json(ROOT / "configs/query_category_ssl_colab.json")
    config["model"].update(model_id=str(model_dir), revision="synthetic-v1", max_length=32, head_hidden_dim=12)
    config["split"]["validation_count"] = 4
    config["training"].update(epochs=2, effective_batch=4, evaluation_batch=2, precision="float32", cpu_threads=2,
                              checkpoint_every_updates=1, log_every_updates=10,
                              backbone_learning_rate=0.001, head_learning_rate=0.002)
    config["ssl"].update(rounds=1, epochs=2, confidence_threshold=0.000001, ramp_updates=0)
    config["smoke"].update(train=8, valid=4, unlabeled=8)
    config["evaluation"]["minimum_validation_accepts"] = 1
    labels = np.tile(np.arange(4), 3)
    split = cp.stratified_split(labels, 4, 42)
    split["unlabeled"] = list(range(12, 20))
    records = {
        "input/queries.json": [{"query_id": f"q{i}", "reviews": [f"{'red' if i % 2 else 'blue'} box {j} {i}"
                                                                   for j in range(5)]} for i in range(20)],
        "input/labels.json": labels.tolist(),
        "input/taxonomy.json": {"paths": PATHS},
        "input/splits.json": split,
        "configs/query_category_ssl_colab.json": config,
    }
    for name, value in records.items():
        cp.write_json(root / name, value)
    cp.write_json(root / "input_manifest.json", {
        "schema_version": "query-category-ssl-v1", "query_count": 20, "labeled_count": 12,
        "split_settings": config["split"],
        "split_sizes": {k: len(v) for k, v in split.items()},
        "sha256": {name: cp.sha256(root / name) for name in records},
    })
    return qc.QueryCategoryInputs(root), config


class QueryCategorySSLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        (ROOT / "tmp").mkdir(exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=ROOT / "tmp")
        cls.root = Path(cls.temp.name)
        cls.model_dir = cls.root / "tiny_deberta"
        cls.model_dir.mkdir()
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue", "box", *map(str, range(30))]
        (cls.model_dir / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        BertTokenizerFast(vocab_file=str(cls.model_dir / "vocab.txt")).save_pretrained(cls.model_dir)
        torch.manual_seed(19)
        DebertaV2Model(DebertaV2Config(
            vocab_size=len(vocab), hidden_size=24, num_hidden_layers=1, num_attention_heads=4,
            intermediate_size=32, max_position_embeddings=64, type_vocab_size=0,
            relative_attention=True, position_buckets=16, max_relative_positions=-1,
            pos_att_type=["p2c", "c2p"], share_att_key=True, position_biased_input=False,
            hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1)).save_pretrained(cls.model_dir)
        cls.data, cls.config = make_bundle(cls.root / "bundle", cls.model_dir)
        cls.output = cls.root / "experiment"
        cls.summary = qc.run_experiment(cls.data, cls.config, cls.output, cls.root / "cache", "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_split_contract_and_config(self):
        qc.validate_config(self.config)
        all_rows = np.concatenate(list(self.data.split.values()))
        np.testing.assert_array_equal(np.sort(all_rows), np.arange(20))
        self.assertEqual(len(np.unique(all_rows)), 20)
        for q in self.data.queries:
            self.assertEqual(set(q), {"query_id", "reviews"})
        bad = deepcopy(self.config)
        bad["ssl"]["strong_review_count"] = 6
        with self.assertRaises(ValueError):
            qc.validate_config(bad)
        bad = deepcopy(self.config)
        bad["split"]["validation_count"] = 5
        with self.assertRaises(ValueError):
            qc.run_experiment(self.data, bad, self.root / "bad_split", self.root / "cache", "cpu")
        bad["split"].update(validation_count=4, seed=123)
        with self.assertRaises(ValueError):
            qc.run_experiment(self.data, bad, self.root / "bad_split", self.root / "cache", "cpu")

    def test_forward_all_reviews_gradients_and_permutation_invariance(self):
        config = deepcopy(self.config)
        config["training"]["gradient_checkpointing"] = False
        model, tokenizer = qc.build_model(self.data, config, torch.device("cpu"), self.root / "cache")
        batch = tokenizer.pad(tokenizer(self.data.queries[0]["reviews"], return_token_type_ids=False),
                              return_tensors="pt", pad_to_multiple_of=8)
        batch = {k: v.reshape(1, 5, -1) for k, v in batch.items()}
        captured = []
        def retain(module, inputs, output):
            output.last_hidden_state.retain_grad()
            captured.append(output.last_hidden_state)
        handle = model.backbone.register_forward_hook(retain)
        values = model(batch)
        F_loss = model.category.loss(values, torch.tensor([0]), config["loss"])[0]
        F_loss.backward()
        self.assertEqual(values.shape, (1, 4))
        self.assertTrue(torch.isfinite(F_loss))
        self.assertTrue(torch.all(captured[0].grad[:, 0].norm(dim=1) > 0))
        handle.remove()
        model.eval()
        with torch.no_grad():
            original = model(batch)
            shuffled = model({k: v[:, [4, 1, 0, 3, 2]] for k, v in batch.items()})
        torch.testing.assert_close(original, shuffled, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(original.logsumexp(1), torch.zeros(1), rtol=0, atol=1e-6)

    def test_tokenization_excludes_metadata_and_tracks_five_reviews(self):
        model, tokenizer = qc.build_model(self.data, self.config, torch.device("cpu"), self.root / "cache")
        data = deepcopy(self.data)
        data.queries[0].update(category_path="SECRET CATEGORY", title="SECRET TITLE", item_id="SECRET ID")
        tokens, stats = qc.tokenize_queries(tokenizer, data, np.array([0]), self.config["model"])
        expected = tokenizer(data.queries[0]["reviews"], return_token_type_ids=False)
        for i in range(5):
            self.assertEqual(tokens[0][i]["input_ids"], expected["input_ids"][i])
        self.assertEqual(stats["reviews"], 5)
        data.queries[0]["reviews"][2] = "red " * 100
        _, stats = qc.tokenize_queries(tokenizer, data, np.array([0]), self.config["model"])
        self.assertEqual(stats["truncated_reviews"], 1)
        self.assertEqual(stats["queries_with_truncation"], 1)

    def test_ssl_teacher_detached_and_student_has_gradients(self):
        teacher_raw = torch.randn(2, 4, requires_grad=True)
        student_raw = torch.randn(2, 4, requires_grad=True)
        teacher = teacher_raw.log_softmax(1)
        student = student_raw.log_softmax(1)
        hard, kl = qc.ssl_terms(student, teacher)
        expected = torch.nn.functional.kl_div(student, teacher.exp(), reduction="none").sum(1)
        torch.testing.assert_close(kl, expected)
        (hard.mean() + 0.5 * kl.mean()).backward()
        self.assertIsNone(teacher_raw.grad)
        self.assertGreater(float(student_raw.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(student_raw.grad).all())

    def test_ssl_training_and_validation_alignment(self):
        self.assertEqual(set(self.summary["stages"]), {"supervised", "ssl_01"})
        self.assertGreater(self.summary["stages"]["ssl_01"]["ssl_backward_examples"], 0)
        for name, stage in self.summary["stages"].items():
            self.assertTrue(stage["gradient_verified"])
            self.assertEqual(stage["successful_updates"], 4)
            self.assertFalse((self.output / name / "last.pt").exists())
            with np.load(self.output / name / "validation_predictions.npz", allow_pickle=False) as f:
                np.testing.assert_array_equal(f["rows"], self.data.split["valid"])
                np.testing.assert_array_equal(f["labels"], self.data.labels[self.data.split["valid"]])
        selected = self.summary["validation"]["top1"]
        self.assertGreaterEqual(selected, self.summary["stages"]["supervised"]["validation"]["top1"])
        with np.load(self.output / "ssl_01_pseudo.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"], self.data.split["unlabeled"])
            self.assertFalse(np.isin(f["rows"], self.data.split["valid"]).any())

    def test_completed_resume_and_reject_config_drift(self):
        again = qc.run_experiment(self.data, self.config, self.output, self.root / "cache", "cpu", resume=True)
        self.assertEqual(again, self.summary)
        bad = deepcopy(self.config)
        bad["ssl"]["confidence_threshold"] = 0.9
        with self.assertRaises(ValueError):
            qc.run_experiment(self.data, bad, self.output, self.root / "cache", "cpu", resume=True)

    def test_mid_epoch_ssl_resume_exact_model_weights(self):
        folder = self.root / "interrupted_ssl"
        original = cp.checkpoint_training
        def stop(path, model, optimizer, scheduler, scaler, state):
            original(path, model, optimizer, scheduler, scaler, state)
            if state["update"] == 1:
                raise InterruptedError("synthetic interruption")
        parent = self.output / "supervised/best.pt"
        pseudo = self.output / "ssl_01_pseudo.npz"
        args = (self.data, self.config, self.data.split, folder, self.root / "cache", "cpu")
        with patch.object(cp, "checkpoint_training", side_effect=stop):
            with self.assertRaises(InterruptedError):
                qc.fit_stage(*args, parent=parent, pseudo_path=pseudo)
        resumed = qc.fit_stage(*args, resume=True, parent=parent, pseudo_path=pseudo)
        expected = torch.load(self.output / "ssl_01/best.pt", map_location="cpu", weights_only=True)
        actual = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        for name, tensor in expected["model"].items():
            torch.testing.assert_close(tensor, actual["model"][name], rtol=0, atol=0)
        self.assertEqual(resumed["validation"], self.summary["stages"]["ssl_01"]["validation"])

    def test_query_export_is_model_predictions_with_scope_flags(self):
        receipt = qc.export_predictions(self.data, self.output, self.root / "cache", "cpu")
        self.assertEqual(receipt["queries"], 20)
        records = cp.read_json(self.output / "query_predictions.json")
        with np.load(self.output / "query_predictions.npz", allow_pickle=False) as f:
            predicted = f["log_probs"].argmax(1)
        self.assertEqual([q["predicted_leaf_id"] for q in records], predicted.tolist())
        self.assertEqual([q["query_id"] for q in records], [q["query_id"] for q in self.data.queries])
        for i, q in enumerate(records):
            self.assertNotIn("reviews", q)
            self.assertEqual(q["in_sample"], i in self.data.split["train"])
            self.assertEqual(q["in_unlabeled_ssl_pool"], i in self.data.split["unlabeled"])
            self.assertEqual(q["selected_model_used_ssl"], self.summary["selected_stage"] != "supervised")

    def test_no_confident_pseudo_labels_skips_ssl_and_preserves_supervised(self):
        config = deepcopy(self.config)
        config["ssl"]["confidence_threshold"] = 1.
        folder = self.root / "zero_pseudo"
        summary = qc.run_experiment(self.data, config, folder, self.root / "cache", "cpu", smoke=True)
        self.assertEqual(summary["selected_stage"], "supervised")
        self.assertEqual(summary["ssl_rounds"][0]["status"], "skipped_no_confident_pseudo_labels")
        with self.assertRaises(ValueError):
            qc.export_predictions(self.data, folder, self.root / "cache", "cpu")

    def test_bounded_profile_preserves_config_and_saves_no_checkpoints(self):
        config = deepcopy(self.config)
        before = deepcopy(config)
        output = self.root / "profile/performance.json"
        result = qp.profile_settings(self.data, config, output, self.root / "cache", "cpu",
                                     updates=1, trials=((2, True), (4, False)))
        self.assertEqual(config, before)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(result["trials"]), 2)
        self.assertTrue(all(r["status"] == "ok" and r["seconds_per_update"] > 0 for r in result["trials"]))
        chosen = cp.read_json(result["selected_config"])
        for section in ("model", "loss", "ssl", "split"):
            self.assertEqual(chosen[section], config[section])
        self.assertEqual(chosen["training"]["effective_batch"], config["training"]["effective_batch"])
        self.assertFalse(list(output.parent.rglob("*.pt")))
        self.assertTrue(set(result["train_rows"]) <= set(self.data.split["train"]))
        with self.assertRaises(FileExistsError):
            qp.profile_settings(self.data, config, output, self.root / "cache", "cpu",
                                 trials=((2, True), (4, False)))

    def test_profile_recovers_from_oom_and_selects_other_candidate(self):
        successful = {"status": "ok", "seconds_per_update": 1., "peak_reserved_bytes": None}
        output = self.root / "oom_profile.json"
        with patch.object(qp, "_trial", side_effect=[torch.cuda.OutOfMemoryError(), successful]):
            result = qp.profile_settings(self.data, self.config, output, self.root / "cache", "cpu",
                                         updates=1, trials=((4, False), (2, True)))
        self.assertEqual(result["trials"][0]["status"], "oom")
        self.assertEqual(result["selected"]["microbatch"], 2)

    def test_roberta_sdpa_query_forward_and_ssl_pipeline(self):
        from tokenizers import ByteLevelBPETokenizer
        directory = self.root / "tiny_roberta"
        directory.mkdir()
        bpe = ByteLevelBPETokenizer()
        bpe.train_from_iterator(["red blue box " + " ".join(map(str, range(30)))], vocab_size=300,
                                special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
        bpe.save_model(str(directory))
        tokenizer = RobertaTokenizerFast(vocab_file=str(directory / "vocab.json"),
                                         merges_file=str(directory / "merges.txt"), model_max_length=32)
        tokenizer.save_pretrained(directory)
        RobertaModel(RobertaConfig(vocab_size=len(tokenizer), hidden_size=24, num_hidden_layers=1,
                                   num_attention_heads=4, intermediate_size=32, max_position_embeddings=34,
                                   pad_token_id=1, bos_token_id=0, eos_token_id=2, type_vocab_size=1)).save_pretrained(directory)
        config = deepcopy(self.config)
        config["model"].update(model_id=str(directory), revision="synthetic-roberta-v1")
        config["training"].update(microbatch=2, gradient_checkpointing=False)
        model, tokenizer = qc.build_model(self.data, config, torch.device("cpu"), self.root / "cache")
        self.assertEqual(model.backbone.config._attn_implementation, "sdpa")
        self.assertTrue(any(type(module).__name__ == "RobertaSdpaSelfAttention" for module in model.modules()))
        data = deepcopy(self.data)
        data.queries[0]["reviews"][0] = "blue " * 100
        rows = np.array([0, 1])
        tokens, stats = qc.tokenize_queries(tokenizer, data, rows, config["model"])
        self.assertGreater(stats["truncated_reviews"], 0)
        values = qc.forward_rows(model, tokenizer, tokens, rows, torch.device("cpu"), torch.float32)
        loss = model.category.loss(values, torch.tensor([0, 1]), config["loss"])[0]
        loss.backward()
        self.assertEqual(values.shape, (2, 4))
        self.assertTrue(torch.isfinite(loss))
        for prefix in ("backbone.", "category."):
            self.assertGreater(cp.gradient_norm(model, prefix), 0)
        folder = self.root / "roberta_experiment"
        result = qc.run_experiment(self.data, config, folder, self.root / "cache", "cpu")
        self.assertTrue(result["stages"]["supervised"]["gradient_verified"])
        self.assertGreater(result["stages"]["ssl_01"]["ssl_backward_examples"], 0)
        receipt = qc.export_predictions(self.data, folder, self.root / "cache", "cpu")
        self.assertEqual(receipt["queries"], len(self.data.queries))


if __name__ == "__main__":
    unittest.main()
