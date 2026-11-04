"""Synthetic ranking arithmetic, leakage, gradient and restart regression tests."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from review_matching.dense_experiment import read_json, write_json
from review_matching.encoder_data import file_sha256
from review_matching.ltr_data import (CandidateCache, FEATURE_NAMES, candidate_features, make_splits,
                                     metrics, prediction_ranks)
from review_matching.ltr_models import RankingHead, BatchStore, fit_standardizer, ranking_loss, sample_pair_indices
from review_matching.ltr_training import train_head, train_lambdamart, predict_mlp, predict_lambdamart
from review_matching.ltr_experiment import validate_config, run_cv
from review_matching.ltr_comparison import export_reference, compare_reference


def fixture(folder, n=30, catalog_size=60, width=16, dim=8):
    rng = np.random.default_rng(20)
    products = rng.normal(size=(catalog_size, dim)).astype(np.float32)
    reviews = rng.normal(size=(n, 5, dim)).astype(np.float32)
    for array in (products, reviews):
        array /= np.linalg.norm(array, axis=-1, keepdims=True)
    candidates, features, targets = [], [], []
    for q in range(n):
        others = np.delete(np.arange(catalog_size), q)
        selected = rng.choice(others, width - 1, replace=False)
        selected = np.sort(np.r_[selected, q if q % 7 else next(x for x in others if x not in selected)])
        target = np.flatnonzero(selected == q)
        targets.append(int(target[0]) if len(target) else -1)
        values = rng.normal(size=(width, len(FEATURE_NAMES))).astype(np.float32)
        values[:, 11:] = np.abs(values[:, 11:])
        if len(target):
            values[target[0], 0] += 3
        candidates.append(selected)
        features.append(values)
    np.concatenate(candidates).astype("<i4").tofile(folder / "candidates.bin")
    np.concatenate(features).astype("<f4").tofile(folder / "features.bin")
    for name, value in {"offsets": np.arange(0, (n + 1) * width, width), "targets": targets,
                        "gold": np.arange(n), "products": products, "reviews": reviews,
                        "dense_ranks": np.full(n, 20), "bm25_ranks": np.full(n, 20), "rrf_ranks": np.full(n, 20)}.items():
        np.save(folder / (name + ".npy"), np.asarray(value), allow_pickle=False)
    write_json(folder / "query_ids.json", [f"q{i}" for i in range(n)])
    write_json(folder / "catalog_ids.json", [f"p{i}" for i in range(catalog_size)])
    write_json(folder / "summary.json", {"status": "complete", "kind": "ltr_cache", "dataset": "train_gold",
        "queries": n, "pairs": n * width, "feature_names": FEATURE_NAMES, "signature": "synthetic",
        "full": False, "artifact_sha256": {p.name: file_sha256(p) for p in folder.iterdir() if p.is_file()}})
    return CandidateCache(folder)


class LTRTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "runs")
        self.folder = Path(self.temp.name)
        (self.folder / "cache").mkdir()
        self.cache = fixture(self.folder / "cache")
        self.suite = read_json(ROOT / "configs/ltr_experiments.json")
        self.config = {**self.suite["mlp"], "epochs": 3, "patience": 5, "device": "cpu", "precision": "float32",
                       "cpu_threads": 2, "autotune": False, "hidden_dims": [16], "projection_dim": 4,
                       "effective_batch_queries": 8, "microbatch_queries": 3, "residual_scale": 0.}

    def tearDown(self):
        # Windows disallows removing live memmaps.
        for name in ("features", "candidates", "products", "reviews"):
            getattr(self.cache, name)._mmap.close()
        self.temp.cleanup()

    def test_feature_scores_and_ties_without_labels(self):
        individual = np.array([[float(i) / 30 for i in range(30)]] * 5, np.float32)
        lexical = np.arange(30, 0, -1, dtype=np.float64)
        c, f, dt, bt = candidate_features(individual, lexical, 10, 10, 60)
        self.assertEqual(len(c), 20)
        np.testing.assert_allclose(f[:, 11], lexical[c])
        self.assertGreater(f[c == 29, 11].item(), 0)  # Dense-only BM25 is truly scored.
        for j, item in enumerate(c):
            expected = (1. / (60 + np.flatnonzero(dt == item)[0] + 1) if item in dt else 0)
            expected += (1. / (60 + np.flatnonzero(bt == item)[0] + 1) if item in bt else 0)
            self.assertAlmostEqual(float(f[j, -1]), expected, places=7)
        np.testing.assert_array_equal(candidate_features(individual[::-1], lexical, 10, 10, 60)[1], f)
        np.testing.assert_array_equal(candidate_features(np.zeros((5, 30)), np.zeros(30), 10, 10, 60)[0], np.arange(10))

    def test_group_splits_no_leakage(self):
        gold = np.repeat(np.arange(30), 2)
        splits = make_splits(gold, 5, .1, 42)
        self.assertEqual(splits, make_splits(gold, 5, .1, 42))
        self.assertEqual(sorted(q for split in splits for q in split["test"]), list(range(60)))
        for split in splits:
            groups = [set(gold[split[key]]) for key in ("train", "valid", "test")]
            self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])

    def test_misses_and_catalog_tie_rule(self):
        queries = np.array([0, 1, 2])
        scores = np.zeros(3 * 16)
        ranks, top = prediction_ranks(self.cache, queries, scores)
        self.assertEqual(ranks[0], 61)
        self.assertEqual(ranks[1], self.cache.targets[1] + 1)
        self.assertTrue(np.all(np.diff(top, axis=1) > 0))
        self.assertEqual(metrics(np.array([1, 10, 61]))["recall@10"], 2 / 3)

    def test_sampling_keeps_only_existing_positive(self):
        rows, mask, targets = sample_pair_indices(self.cache, np.array([0, 1, 2]), 5, .6, np.random.default_rng(1))
        self.assertEqual(mask[0].sum(), 16)  # Missing positive was not injected.
        self.assertEqual(targets[0], -1)
        for i, q in enumerate([1, 2], 1):
            self.assertEqual(mask[i].sum(), 6)
            selected = rows[i, mask[i]]
            self.assertEqual(len(np.unique(selected)), 6)
            self.assertEqual(self.cache.candidates[selected[targets[i]]], q)

    def test_loss_gradients_and_mask(self):
        for objective in ("listwise", "lambda_ndcg"):
            s = torch.tensor([[.5, -.1, 100.], [.2, .7, -.2]], requires_grad=True)
            mask = torch.tensor([[True, True, False], [True, True, True]])
            loss = ranking_loss(s, torch.tensor([0, 1]), mask, objective)
            loss.backward()
            self.assertTrue(torch.isfinite(s.grad).all())
            self.assertEqual(s.grad[0, 2], 0)
            self.assertLess(s.grad[0, 0], 0)
            self.assertGreater(s.grad[0, 1], 0)
            if objective == "listwise":
                expected = (-torch.log_softmax(s[0, :2], 0)[0] - torch.log_softmax(s[1], 0)[1]) / 2
                torch.testing.assert_close(loss, expected)

    def test_standardizer_uses_training_only(self):
        mean, scale = fit_standardizer(self.cache, [1, 2])
        rows = self.cache.pair_rows([1, 2])
        np.testing.assert_allclose(mean, self.cache.features[rows].mean(0), atol=3e-7)
        np.testing.assert_allclose(scale, self.cache.features[rows].std(0), atol=3e-7)

    def test_projection_gradient_permutation_and_eval_reload(self):
        torch.manual_seed(4)
        config = {**self.config, "head": "interaction", "dropout": 0.}
        model = RankingHead(len(FEATURE_NAMES), 8, config)
        store = BatchStore(self.cache, "cpu", "cpu", .5, True)
        batch, targets, mask = store.batch(np.array([1, 2, 3]))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        for _ in range(3):
            optimizer.zero_grad()
            ranking_loss(model(**batch), targets, mask, "listwise").backward()
            optimizer.step()
        self.assertGreater(model.projection.weight.grad.abs().sum(), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        model.eval()
        with torch.no_grad():
            expected = model(**batch)
            permuted = {**batch, "reviews": batch["reviews"][:, [3, 1, 4, 0, 2]]}
            torch.testing.assert_close(expected, model(**permuted))
            restored = RankingHead(len(FEATURE_NAMES), 8, config)
            restored.load_state_dict(model.state_dict())
            restored.eval()
            torch.testing.assert_close(expected, restored(**batch))

    def test_exact_epoch_resume_optimizer_scheduler_rng(self):
        import review_matching.ltr_training as training
        full, resumed = self.folder / "full", self.folder / "resumed"
        full.mkdir(); resumed.mkdir()
        train, valid = np.arange(20), np.arange(20, 30)
        train_head(self.cache, train, valid, self.config, 42, full, "same")
        original = training.atomic_checkpoint

        def interrupt(path, state):
            original(path, state)
            if path.name == "last.pt" and state["epoch"] == 0:
                raise RuntimeError("simulated interruption")

        with patch.object(training, "atomic_checkpoint", interrupt):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                train_head(self.cache, train, valid, self.config, 42, resumed, "same")
        train_head(self.cache, train, valid, self.config, 42, resumed, "same", resume=True)
        a = torch.load(full / "last.pt", weights_only=True)
        b = torch.load(resumed / "last.pt", weights_only=True)
        for key in a["model"]:
            torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
        self.assertEqual(a["scheduler"], b["scheduler"])
        self.assertEqual(a["best_epoch"], b["best_epoch"])
        np.testing.assert_array_equal(predict_mlp(self.cache, valid, full, self.config), predict_mlp(self.cache, valid, resumed, self.config))

    def test_actual_lightgbm_custom_metric_reload(self):
        config = {**self.suite["lambdamart"], "rounds": 5, "patience": 3, "min_data_in_leaf": 2, "cpu_threads": 2}
        folder = self.folder / "lambda"
        folder.mkdir()
        valid = np.arange(20, 30)
        result = train_lambdamart(self.cache, np.arange(20), valid, config, 42, folder)
        values = predict_lambdamart(self.cache, valid, folder, 2)
        ranks, _ = prediction_ranks(self.cache, valid, values)
        recorded = read_json(folder / "history.json")["inner_validation"]["recall_at_10"][result["best_iteration"] - 1]
        self.assertEqual(metrics(ranks)["recall@10"], recorded)
        self.assertLessEqual(recorded, (self.cache.targets[valid] >= 0).mean())

    def test_config_rejects_typo(self):
        validate_config(self.suite)
        bad = copy.deepcopy(self.suite)
        bad["variants"]["mlp_features"]["overrides"]["learnin_rate"] = .1
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_separate_entry_points_reject_other_family_before_loading_data(self):
        aws = validate_config(read_json(ROOT / "configs/ltr_mlp_aws.json"))
        local = validate_config(read_json(ROOT / "configs/ltr_lambdamart_local.json"))
        self.assertNotIn("lambdamart", aws)
        self.assertNotIn("mlp", local)
        self.assertEqual(aws["split"], local["split"])
        with self.assertRaisesRegex(ValueError, "only mlp"):
            run_cv("missing-cache", ROOT / "configs/ltr_lambdamart_local.json", allowed_kind="mlp")
        with self.assertRaisesRegex(ValueError, "only lambdamart"):
            run_cv("missing-cache", ROOT / "configs/ltr_mlp_aws.json", allowed_kind="lambdamart")

    def test_mlp_entry_imports_without_lightgbm(self):
        import subprocess
        script = '''import builtins, runpy, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] == 'lightgbm':
        raise AssertionError('AWS MLP imported LightGBM')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
sys.argv = ['scripts/mlp.py', '--help']
runpy.run_path('scripts/mlp.py', run_name='__main__')
'''
        result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_portable_oof_comparison_checks_pool_split_and_hash(self):
        cv = self.folder / "cv"
        cv.mkdir()
        cache_summary = read_json(self.cache.path / "summary.json")
        cache_summary["full"] = True
        write_json(self.cache.path / "summary.json", cache_summary)
        ranks = np.full(len(self.cache.targets), 11, np.int32)
        ranks[1:5] = 1
        np.savez(cv / "lambda_base_oof.npz", queries=np.arange(len(ranks)), ranks=ranks)
        write_json(cv / "config.json", self.suite)
        write_json(cv / "splits.json", make_splits(self.cache.gold, 5, .1, 42))
        report = {"status": "complete", "cache": str(self.cache.path), "cache_signature": "synthetic",
                  "evaluation": "synthetic", "results": {"lambda_base": {"full_oof": True, "metrics": metrics(ranks)}},
                  "artifact_sha256": {p.name: file_sha256(p) for p in cv.iterdir()}}
        write_json(cv / "summary.json", report)
        reference = export_reference(cv, self.folder / "reference.json")
        result = compare_reference(cv, reference)
        self.assertEqual(result["results"]["lambda_base"]["vs_lambda_base"]["delta_recall@10"], 0.)
        metadata = read_json(reference)
        metadata["pool_sha256"]["candidates.bin"] = "different"
        write_json(reference, metadata)
        with self.assertRaisesRegex(ValueError, "candidates/splits differ"):
            compare_reference(cv, reference)


if __name__ == "__main__":
    unittest.main()
