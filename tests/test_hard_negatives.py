"""Synthetic-only checks for category mining, overlap handling and artifact reload."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.dense_experiment import read_json, write_json
from review_matching.hard_negatives import (
    HardNegativePool, build_pools, enlarged_split, ranked_pools, sample_row, training_path_map,
)
from review_matching.lora_model import CategoryTree, retrieval_scores
from review_matching.paths import PROJECT_ROOT


class HardNegativeTests(unittest.TestCase):
    def test_split_preserves_valid_and_rejects_seen_product(self):
        split = {"train": [0, 1], "valid": [2], "test": [3]}
        self.assertEqual(enlarged_split(split, np.arange(4)),
                         {"train": [0, 1, 3], "valid": [2], "test": []})
        with self.assertRaisesRegex(ValueError, "product groups overlap"):
            enlarged_split(split, np.array([0, 1, 0, 3]))
        with self.assertRaisesRegex(ValueError, "partition"):
            enlarged_split({"train": [0, 1], "valid": [2], "test": [2]}, np.arange(4))

    def test_path_map_never_reads_validation_label(self):
        tree = CategoryTree([("A", "B", "C", "D")])
        queries = [{"category_path": "A > B > C > D"}, {"category_path": "invalid held-out label"}]
        paths, labels, _ = training_path_map(queries, [0], np.array([0, 1]), tree, 3)
        np.testing.assert_array_equal(paths, [0, -1, -1])
        self.assertEqual(labels.shape, (1, 4))

    def test_ranking_ties_gold_exclusion_and_bm25_order(self):
        scores = np.array([.7, .7, .1, .9, .7, .2], dtype=np.float32)
        pools, sources, ranks = ranked_pools(scores, 3, [1, 3, 4], [3, 4, 4, 0, 2],
                                             {"same_path": 4, "global_dense": 4, "bm25": 5})
        np.testing.assert_array_equal(pools["same_path"], [1, 4])
        np.testing.assert_array_equal(pools["global_dense"], [0, 1, 4, 5])
        np.testing.assert_array_equal(pools["bm25"], [4, 0, 2])
        np.testing.assert_array_equal(sources["bm25"], [2, 4, 5])
        np.testing.assert_array_equal(ranks, [2, 3, 6, 1, 4, 5])

    def test_sampling_deduplicates_sources_without_random_fill(self):
        pools = {"same_path": np.arange(1, 9), "global_dense": np.arange(1, 16),
                 "bm25": np.arange(1, 21)}
        counts = {p: len(v) for p, v in pools.items()}
        sampling = {"same_path": 4, "global_dense": 2, "bm25": 1}
        first = sample_row(pools, counts, 0, 13, 0, 42, sampling)
        self.assertEqual(first, sample_row(pools, counts, 0, 13, 0, 42, sampling))
        self.assertNotEqual(first, sample_row(pools, counts, 0, 13, 1, 42, sampling))
        self.assertEqual(len(set(first)), 8)
        self.assertTrue(set(first[1:5]) <= set(pools["same_path"]))
        self.assertTrue(set(first[5:7]) <= set(pools["global_dense"]))
        self.assertIn(first[7], pools["bm25"])
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            sample_row({p: np.array([1]) for p in pools}, {p: 1 for p in pools}, 0, 13, 0, 42, sampling)

    def test_build_verify_reload_and_exact_scoring(self):
        config = read_json(PROJECT_ROOT / "configs/hard_negative_stage2.json")
        config["pool_depths"] = {"same_path": 6, "global_dense": 12, "bm25": 12}
        config["runtime"].update(batch_size=5, cpu_threads=2, progress_every=100)
        config["validation"]["cutoffs"] = [1, 10, 20]
        rng = np.random.default_rng(19)
        products = rng.normal(size=(32, 8)).astype(np.float32)
        products /= np.linalg.norm(products, axis=-1, keepdims=True)
        reviews = rng.normal(size=(28, 5, 8)).astype(np.float32)
        reviews /= np.linalg.norm(reviews, axis=-1, keepdims=True)
        tree = CategoryTree([("A", "B", "C", "D"), ("E", "F", "G", "H")])
        queries = [{"category_path": "A > B > C > D" if q % 2 == 0 else "E > F > G > H"}
                   for q in range(28)]
        # Any attempt to use validation category targets would fail.
        for q in range(24, 28):
            queries[q]["category_path"] = "forbidden validation label"
        source = {"train": list(range(18)), "test": list(range(18, 24)), "valid": list(range(24, 28))}
        gold = np.arange(28)
        split = enlarged_split(source, gold)
        bm_ids = np.tile(np.arange(12), (28, 1))
        bm_scores = np.tile(np.arange(12, 0, -1, dtype=np.float64), (28, 1))
        inputs = ([f"p{i}" for i in range(32)], [f"q{i}" for i in range(28)], queries, tree, gold,
                  {"catalog": "synthetic", "train_gold": "synthetic"}, source, split,
                  products, reviews, bm_ids, bm_scores, {"synthetic": True})
        (PROJECT_ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "tmp") as temp:
            config["output_dir"] = str(Path(temp) / "pool")
            with patch("review_matching.hard_negatives.load_inputs", return_value=inputs):
                report = build_pools(config)
            self.assertEqual(report["validation"]["status"], "passed")
            pool = HardNegativePool(config["output_dir"])
            self.assertEqual(pool.verify()["queries_checked"], 24)
            with self.assertRaises(KeyError):
                pool.sample(24, 0)
            with torch.inference_mode():
                score = retrieval_scores(torch.from_numpy(reviews[:1]), torch.from_numpy(products), "top2")[0].numpy()
            ids = pool.pools["same_path"][0]
            np.testing.assert_allclose(pool.array("same_path_dense_scores")[0], score[ids], atol=1e-7)
            np.testing.assert_array_equal(pool.array("sampled_epoch0_indices")[0], pool.sample(0, 0))
            pool.close()
            manifest_file = pool.directory / "manifest.json"
            manifest = read_json(manifest_file)
            write_json(manifest_file, {**manifest, "status": "mining"})
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                HardNegativePool(pool.directory)
            write_json(manifest_file, manifest)
            with (pool.directory / "train_gold.npy").open("ab") as handle:
                handle.write(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                HardNegativePool(pool.directory)


if __name__ == "__main__":
    unittest.main()
