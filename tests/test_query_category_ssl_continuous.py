"""Offline real RoBERTa forward/backward, teacher swap and exact resume."""

from copy import deepcopy
import hashlib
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
from tokenizers import ByteLevelBPETokenizer
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast
from review_matching import category_hierarchy as cp
from review_matching import query_category_ssl as qc
from review_matching import query_category_ssl_continuous as continuous
from test_query_category_ssl import make_bundle


class ContinuousSSLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        (ROOT / "tmp").mkdir(exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=ROOT / "tmp")
        cls.root = Path(cls.temp.name)
        model_dir = cls.root / "tiny_roberta"
        model_dir.mkdir()
        bpe = ByteLevelBPETokenizer()
        bpe.train_from_iterator(["red blue box " + " ".join(map(str, range(30)))], vocab_size=300,
                                special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
        bpe.save_model(str(model_dir))
        tokenizer = RobertaTokenizerFast(vocab_file=str(model_dir / "vocab.json"),
                                         merges_file=str(model_dir / "merges.txt"), model_max_length=32)
        tokenizer.save_pretrained(model_dir)
        torch.manual_seed(19)
        RobertaModel(RobertaConfig(vocab_size=len(tokenizer), hidden_size=24, num_hidden_layers=1,
                                   num_attention_heads=4, intermediate_size=32, max_position_embeddings=34,
                                   pad_token_id=1, bos_token_id=0, eos_token_id=2,
                                   hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1)).save_pretrained(model_dir)
        cls.data, parent_config = make_bundle(cls.root / "bundle", model_dir)
        parent_config["training"].update(microbatch=2, gradient_checkpointing=False)
        parent_config["ssl"]["enabled"] = False
        cls.parent = cls.root / "parent"
        qc.run_experiment(cls.data, parent_config, cls.parent, cls.root / "cache", "cpu")
        cls.parent_hashes = {p.relative_to(cls.parent).as_posix(): cp.sha256(p) for p in cls.parent.rglob("*") if p.is_file()}
        cls.config = deepcopy(parent_config)
        cls.config["ssl"].update(enabled=True, confidence_threshold=0.000001, ramp_updates=3)
        cls.config["continuous"] = {
            "max_epochs": 3, "early_stopping_patience": 10, "min_delta": 0.,
            "teacher_refresh_epochs": 1, "lr_factor": .5, "lr_patience": 0,
            "minimum_lr_multiplier": .02}
        cls.output = cls.root / "continuous"
        cls.summary = continuous.train(cls.data, cls.config, cls.output, cls.root / "cache", cls.parent, "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_full_path_and_parent_preservation(self):
        self.assertEqual(self.summary["epochs_completed"], 3)
        self.assertEqual(self.summary["stop_reason"], "max_epochs")
        self.assertTrue(self.summary["gradient_verified"])
        self.assertEqual(self.summary["successful_updates"], 6)
        self.assertGreater(self.summary["ssl_successful_updates"], 0)
        self.assertGreaterEqual(self.summary["validation"]["top1"], self.summary["initial_validation"]["top1"])
        self.assertEqual(self.parent_hashes, {p.relative_to(self.parent).as_posix(): cp.sha256(p)
                                            for p in self.parent.rglob("*") if p.is_file()})
        last = torch.load(self.output / "last.pt", map_location="cpu", weights_only=False)
        self.assertTrue(all(int(v["step"]) == 6 for v in last["optimizer"]["state"].values()))
        self.assertEqual(last["scheduler"]["last_epoch"], 4)  # Initial baseline plus three epoch metrics.
        for row in self.summary["teacher_refreshes"]:
            with np.load(self.output / "pseudo" / row["file"], allow_pickle=False) as f:
                np.testing.assert_array_equal(f["rows"], self.data.split["unlabeled"])
                self.assertFalse(np.isin(f["rows"], self.data.split["valid"]).any())
        qc.export_predictions(self.data, self.output, self.root / "cache", "cpu")
        records = cp.read_json(self.output / "query_predictions.json")
        self.assertEqual(len(records), len(self.data.queries))
        self.assertTrue(all(r["selected_model_used_ssl"] == (self.summary["selected_stage"] != "supervised") for r in records))

    def test_teacher_refresh_restores_student_optimizer_and_rng(self):
        cp.seed_runtime(42, 2)
        model, tokenizer = qc.build_model(self.data, self.config, torch.device("cpu"), self.root / "cache")
        tokens, _ = qc.tokenize_queries(tokenizer, self.data, np.arange(20), self.config["model"])
        optimizer = cp.optimizer_for(model, self.config["training"])
        rows = self.data.split["train"][:2]
        model.train()
        loss = model.category.loss(qc.forward_rows(model, tokenizer, tokens, rows, torch.device("cpu"), torch.float32),
                                   torch.as_tensor(self.data.labels[rows]), self.config["loss"])[0]
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        snapshot = {k: v.clone() for k, v in model.state_dict().items()}
        opt = deepcopy(optimizer.state_dict())
        torch_rng = torch.get_rng_state().clone()
        teacher, _ = continuous._pseudo(self.data, self.config, self.root / "swap_pseudo",
            self.parent / "supervised/best.pt", 0, model, tokenizer, tokens,
            self.data.split["unlabeled"], torch.device("cpu"), torch.float32)
        self.assertEqual(teacher.shape, (8, 4))
        self.assertTrue(model.training)
        self.assertFalse(teacher.requires_grad)
        torch.testing.assert_close(torch.get_rng_state(), torch_rng, rtol=0, atol=0)
        for key, tensor in snapshot.items():
            torch.testing.assert_close(model.state_dict()[key], tensor, rtol=0, atol=0)
        for key, value in opt["state"].items():
            for name, tensor in value.items():
                torch.testing.assert_close(optimizer.state_dict()["state"][key][name], tensor, rtol=0, atol=0)

    def test_exact_resume_across_mid_epoch_and_teacher_boundary(self):
        original = cp.checkpoint_training
        for stop_update in (1, 2):
            folder = self.root / f"resume_{stop_update}"
            def interrupt(path, model, optimizer, scheduler, scaler, state):
                original(path, model, optimizer, scheduler, scaler, state)
                if state["update"] == stop_update and (stop_update == 1 or state["epoch"] == 1):
                    raise InterruptedError("synthetic interruption")
            args = (self.data, self.config, folder, self.root / "cache")
            with patch.object(cp, "checkpoint_training", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    continuous.train(*args, initial_run=self.parent, device_name="cpu")
            actual = continuous.train(*args, device_name="cpu", resume=True)
            expected_last = torch.load(self.output / "last.pt", map_location="cpu", weights_only=False)
            actual_last = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
            for key, tensor in expected_last["model"].items():
                torch.testing.assert_close(actual_last["model"][key], tensor, rtol=0, atol=0)
            self.assertEqual(actual_last["history"], expected_last["history"])
            self.assertEqual(actual_last["scheduler"], expected_last["scheduler"])
            self.assertEqual(actual["validation"], self.summary["validation"])
            for key, value in expected_last["optimizer"]["state"].items():
                for name, tensor in value.items():
                    torch.testing.assert_close(actual_last["optimizer"]["state"][key][name], tensor, rtol=0, atol=0)

    def test_early_stop_and_lr_decay_with_zero_pseudo_acceptance(self):
        config = deepcopy(self.config)
        config["ssl"]["confidence_threshold"] = 1.
        config["continuous"].update(max_epochs=10, early_stopping_patience=3, min_delta=1.)
        folder = self.root / "early_stop"
        summary = continuous.train(self.data, config, folder, self.root / "cache", self.parent, "cpu")
        self.assertEqual(summary["epochs_completed"], 3)
        self.assertEqual(summary["stop_reason"], "early_stopping")
        self.assertEqual(summary["ssl_backward_examples"], 0)
        history = cp.read_json(folder / "history.json")
        self.assertLess(history[-1]["next_lr"][0], history[0]["lr"][0])

    def test_extend_early_stop_from_original_runtime(self):
        config = deepcopy(self.config)
        config["continuous"].update(max_epochs=3, early_stopping_patience=3, min_delta=1.)
        folder = self.root / "extension_source"
        original = continuous.train(self.data, config, folder, self.root / "cache", self.parent, "cpu")
        self.assertEqual(original["stop_reason"], "early_stopping")
        run = cp.read_json(folder / "run.json")
        # Exercise the identity recorded by the already-distributed Colab runtime.
        legacy_identity = continuous.run_identity(self.data, config, run["initialization"],
            torch.device("cpu"), torch.float32, False, continuous.ORIGINAL_CONTINUOUS_SHA256)
        original_state = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        run["identity"] = original["identity"] = original_state["identity"] = legacy_identity
        cp.write_json(folder / "run.json", run)
        cp.write_json(folder / "summary.json", original)
        cp.save_checkpoint(folder / "last.pt", original_state)
        original_hashes = {p.relative_to(folder): cp.sha256(p) for p in folder.rglob("*") if p.is_file()}
        self.assertEqual(continuous.train(self.data, config, folder, self.root / "cache",
                                         device_name="cpu", resume=True), original)

        branch = self.root / "extension_branch"
        prepared = continuous.extend_early_stopped_run(self.data, folder, branch, "cpu")
        self.assertEqual(prepared["epoch"], 3)
        branch_state = torch.load(branch / "last.pt", map_location="cpu", weights_only=False)
        self.assertEqual(branch_state["bad_epochs"], 0)
        self.assertIsNone(branch_state["stop_reason"])
        self.assertEqual(branch_state["teacher"], original_state["teacher"])
        self.assertEqual(branch_state["stopping_best_top1"], original_state["stopping_best_top1"])
        for key in ("model", "optimizer"):
            torch.testing.assert_close(branch_state[key], original_state[key], rtol=0, atol=0)
        for key in ("scheduler", "scaler"):
            self.assertEqual(branch_state[key], original_state[key])
        torch.testing.assert_close(branch_state["rng"]["torch"], original_state["rng"]["torch"], rtol=0, atol=0)
        self.assertEqual(branch_state["rng"]["python"], original_state["rng"]["python"])
        np.testing.assert_equal(branch_state["rng"]["numpy"], original_state["rng"]["numpy"])
        with self.assertRaises(ValueError):
            continuous.extend_early_stopped_run(self.data, folder, branch, "cpu")

        branch_config = cp.read_json(branch / "config.json")
        self.assertIsNone(branch_config["continuous"]["max_epochs"])
        summary = continuous.train(self.data, branch_config, branch, self.root / "cache", device_name="cpu", resume=True)
        self.assertEqual(summary["stop_reason"], "early_stopping")
        self.assertEqual(summary["epochs_completed"], 6)
        history = cp.read_json(branch / "history.json")
        self.assertEqual(history[3]["lr"], prepared["lr"])
        expected_teacher = (original_state["best_sha256"] if original_state["next_refresh_epoch"] <= 3
                            else original_state["teacher"]["teacher_checkpoint_sha256"])
        self.assertEqual(history[3]["teacher_sha256"], expected_teacher)
        self.assertEqual(original_hashes, {p.relative_to(folder): cp.sha256(p) for p in folder.rglob("*") if p.is_file()})

    def test_runtime_transfer_restarts_schedule_and_resumes_with_saved_config(self):
        from scripts import query_category_ssl_continuous_colab as cli

        config = deepcopy(self.config)
        config["continuous"].update(max_epochs=2, early_stopping_patience=2, min_delta=1.)
        folder, branch = self.root / "transfer_source", self.root / "transfer_branch"
        original = continuous.train(self.data, config, folder, self.root / "cache", self.parent, "cpu")
        original_hash = cp.sha256(folder / "last.pt")
        original_state = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        overrides = {"training": {"microbatch": 1, "evaluation_batch": 1, "precision": "float32"},
                     "continuous": {"max_epochs": 3, "early_stopping_patience": 8,
                                    "lr_patience": 3, "minimum_lr_multiplier": .25},
                     "restart_lr_multiplier": 2.}
        with patch.object(qc, "runtime_versions", return_value={"test": "destination"}):
            with self.assertRaisesRegex(ValueError, "runtime environment"):
                continuous.extend_early_stopped_run(self.data, folder, branch, "cpu")
            prepared = continuous.extend_early_stopped_run(self.data, folder, branch, "cpu", overrides)
            state = torch.load(branch / "last.pt", map_location="cpu", weights_only=False)
            torch.testing.assert_close(state["model"], original_state["model"], rtol=0, atol=0)
            torch.testing.assert_close(state["optimizer"]["state"], original_state["optimizer"]["state"],
                                       rtol=0, atol=0)
            self.assertEqual(prepared["lr"], [g["lr"] * 2 for g in original_state["optimizer"]["param_groups"]])
            self.assertEqual(state["teacher"], original_state["teacher"])
            self.assertTrue(state["rebaseline_runtime"])

            args = ["cli", "train", "--bundle", str(self.data.root), "--output", str(branch),
                    "--cache-dir", str(self.root / "cache"), "--device", "cpu", "--resume"]
            save = cp.checkpoint_training

            def interrupt_after_rebaseline(path, model, optimizer, scheduler, scaler, state):
                save(path, model, optimizer, scheduler, scaler, state)
                if state["update"] == original_state["update"] and "transfer_validation" in state:
                    raise InterruptedError("after destination re-evaluation")

            with patch.object(sys, "argv", args):
                with patch.object(cp, "checkpoint_training", side_effect=interrupt_after_rebaseline):
                    with self.assertRaises(InterruptedError):
                        cli.main()
                cli.main()

        last = torch.load(branch / "last.pt", map_location="cpu", weights_only=False)
        result = cp.read_json(branch / "summary.json")
        self.assertEqual(result["epochs_completed"], 3)
        self.assertEqual(result["stop_reason"], "max_epochs")
        self.assertEqual(result["transfer_validation"]["epoch"], original["best_epoch"])
        self.assertEqual(last["scheduler"]["patience"], 3)
        self.assertEqual(last["scheduler"]["min_lrs"], [lr * .25 for lr in prepared["lr"]])
        self.assertEqual(last["history"][:2], original_state["history"])
        self.assertEqual(last["history"][2]["lr"], prepared["lr"])
        self.assertGreater(last["ssl_backward_examples"], original_state["ssl_backward_examples"])
        self.assertTrue(last["gradient_verified"])
        self.assertEqual(cp.sha256(folder / "last.pt"), original_hash)

    def test_resume_after_new_best_teacher_refresh(self):
        # Force monotonically improving selection metrics while retaining real
        # model forwards/backwards. This exercises changed teachers, not just
        # cache reuse, including an interruption immediately after cache commit.
        original_metrics, original_save = qc.metrics_for, cp.checkpoint_training
        mapping = {}
        def controlled_metrics(values, labels, taxonomy, settings):
            metrics, classes = original_metrics(values, labels, taxonomy, settings)
            key = hashlib.sha256(values.numpy().tobytes()).hexdigest()
            if key not in mapping:
                mapping[key] = 0.1 * (len(mapping) + 1)
            metrics["top1"] = mapping[key]
            return metrics, classes
        expected_folder, resumed_folder = self.root / "changing_teacher", self.root / "changing_teacher_resume"
        with patch.object(qc, "metrics_for", side_effect=controlled_metrics):
            expected = continuous.train(self.data, self.config, expected_folder, self.root / "cache", self.parent, "cpu")
            def interrupt(path, model, optimizer, scheduler, scaler, state):
                original_save(path, model, optimizer, scheduler, scaler, state)
                if state["epoch"] == 1 and len(state["refreshes"]) == 2:
                    raise InterruptedError("after new best teacher cache commit")
            with patch.object(cp, "checkpoint_training", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    continuous.train(self.data, self.config, resumed_folder, self.root / "cache", self.parent, "cpu")
            actual = continuous.train(self.data, self.config, resumed_folder, self.root / "cache", device_name="cpu", resume=True)
        self.assertEqual(expected["best_epoch"], 3)
        self.assertFalse(expected["teacher_refreshes"][1]["reused"])
        self.assertNotEqual(expected["teacher_refreshes"][0]["teacher_checkpoint_sha256"],
                            expected["teacher_refreshes"][1]["teacher_checkpoint_sha256"])
        a = torch.load(expected_folder / "last.pt", map_location="cpu", weights_only=False)
        b = torch.load(resumed_folder / "last.pt", map_location="cpu", weights_only=False)
        for key, tensor in a["model"].items():
            torch.testing.assert_close(b["model"][key], tensor, rtol=0, atol=0)
        self.assertEqual(a["history"], b["history"])
        self.assertEqual(expected["validation"], actual["validation"])

    def test_resume_contract_and_smoke_export_guard(self):
        again = continuous.train(self.data, self.config, self.output, self.root / "cache", device_name="cpu", resume=True)
        self.assertEqual(again, self.summary)
        bad = deepcopy(self.config)
        bad["continuous"]["max_epochs"] += 1
        with self.assertRaises(ValueError):
            continuous.train(self.data, bad, self.output, self.root / "cache", device_name="cpu", resume=True)
        folder = self.root / "smoke"
        continuous.train(self.data, continuous.smoke_config(self.config), folder, self.root / "cache", self.parent, "cpu", smoke=True)
        with self.assertRaises(ValueError):
            qc.export_predictions(self.data, folder, self.root / "cache", "cpu")
        bad = deepcopy(self.config)
        bad["model"]["max_length"] = 16
        with self.assertRaises(ValueError):
            continuous.inspect_initial_run(self.data, bad, self.parent)
        with self.assertRaises(ValueError):
            continuous.train(self.data, self.config, self.parent / "nested_run", self.root / "cache", self.parent, "cpu")


if __name__ == "__main__":
    unittest.main()
