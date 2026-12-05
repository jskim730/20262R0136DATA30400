"""Regression checks for the report-only Stage 1 ablations."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_matching.contriever_maxsim_data import fingerprint
from review_matching.contriever_maxsim_model import score_tile
from review_matching.contriever_maxsim_training import check_frozen_source, reuse_frozen, validate_config
from review_matching.dense_experiment import read_json, write_json
from review_matching.encoder_data import file_sha256
from review_matching.maxsim import maxsim_scores, pool_content, pooled_scores, top3_reviews


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.reviews = torch.tensor([[[1., 0.], [0., 1.]], [[1., 0.], [0., 0.]],
                                     [[0., 1.], [0., 0.]], [[1., 0.], [0., 0.]],
                                     [[0., 1.], [0., 0.]]])
        self.review_mask = torch.tensor([[True, True], [True, False], [True, False],
                                         [True, False], [True, False]])
        self.products = torch.tensor([[[-1., 0.], [0., 0.]], [[0., -1.], [1., 0.]]])
        self.product_mask = torch.tensor([[True, False], [True, True]])

    def test_maxsim_matches_pre_ablation_scores(self):
        # Frozen float32 results for these tensors from both pre-ablation scoring paths.
        expected = torch.tensor([[-1. / 6., 5. / 6.]])
        actual = score_tile(self.reviews[None], self.review_mask[None], self.products, self.product_mask)
        packed = maxsim_scores(self.reviews[self.review_mask], [2, 1, 1, 1, 1],
                               self.products, self.product_mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(top3_reviews(packed)[None], expected, rtol=0, atol=0)

    def test_pooled_matches_manual_cosine_ignores_padding_and_backpropagates(self):
        reviews = torch.stack([self.reviews, self.reviews.flip(0)]).requires_grad_()
        masks = torch.stack([self.review_mask, self.review_mask.flip(0)])
        products = self.products.clone().requires_grad_()
        scores = pooled_scores(pool_content(reviews, masks), pool_content(products, self.product_mask))
        expected = []
        for query, mask in zip(reviews, masks):
            refs = [review[valid].mean(0) for review, valid in zip(query, mask)]
            row = []
            for product, valid in zip(products, self.product_mask):
                mean = product[valid].mean(0)
                cosines = sorted(F.cosine_similarity(review, mean, dim=0).item() for review in refs)
                row.append(sum(cosines[-3:]) / 3)
            expected.append(row)
        self.assertEqual(scores.shape, (2, 2))
        torch.testing.assert_close(scores, torch.tensor(expected))
        padded_reviews = F.pad(reviews, (0, 0, 0, 2), value=1000.)
        padded_products = F.pad(products, (0, 0, 0, 3), value=-1000.)
        padded_scores = pooled_scores(pool_content(padded_reviews, F.pad(masks, (0, 2), value=False)),
                                     pool_content(padded_products, F.pad(self.product_mask, (0, 3), value=False)))
        torch.testing.assert_close(padded_scores, scores)
        scores.sum().backward()
        for grad, mask in ((reviews.grad, masks), (products.grad, self.product_mask)):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad[mask].abs().sum().item(), 0)
            self.assertEqual(grad[~mask].count_nonzero().item(), 0)


class AblationConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = read_json(ROOT / "reports/contriever_stage2_diagnostics_20261116.json")["config"]

    def test_archived_fingerprint_and_single_factor_configs(self):
        self.assertNotIn("scoring", self.config)
        validate_config(self.config)
        self.assertEqual(fingerprint(self.config), "23a93555e60edefa919ff8ce4b1ee2cfd4d9d94d015d9f67a7b64a955de5c3d9")
        nocat = read_json(ROOT / "configs/contriever_abl_nocat.json")
        pooled = read_json(ROOT / "configs/contriever_abl_pooled.json")
        self.assertEqual(nocat, {**self.config, "category": {**self.config["category"],
                                                            "query_weight": 0, "doc_weight": 0}})
        self.assertEqual(pooled, {**self.config, "scoring": "pooled"})
        for config in (nocat, pooled):
            validate_config(config)
            self.assertNotEqual(fingerprint(config), fingerprint(self.config))
        with self.assertRaisesRegex(ValueError, "scoring"):
            validate_config({**self.config, "scoring": "mean"})

    def test_frozen_copy_rejects_each_provenance_mismatch_and_preserves_arrays(self):
        fields = ("seed", "data_dir", "data_manifest_sha256", "split_sha256", "validation_count",
                  "bm25_run", "model_id", "revision", "product_fields", "query_length", "doc_length",
                  "mining")
        inputs = {"catalog_sha256": "a", "queries_sha256": "b", "split_sha256": "c", "bm25_sha256": {}}
        data = SimpleNamespace(identity=inputs, train=np.array([4, 7]), valid=np.array([2, 3]),
                               catalog=range(120))
        arrays = {"dense": np.tile(np.arange(100, dtype=np.int32), (2, 1)),
                  "gold_ranks": np.array([2, 9], dtype=np.int32), "query_rows": data.valid}
        with TemporaryDirectory() as folder:
            source = Path(folder) / "reference"
            source.mkdir()
            target = source.parent / "frozen.npz"
            origin = source / "frozen.npz"
            write_json(source / "config.json", self.config)
            write_json(source / "inputs.json", inputs)
            np.savez(origin, identity="source", **arrays)
            for field in fields:
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    check_frozen_source(source, {**self.config, field: None}, inputs)
            mismatch = deepcopy(self.config)
            mismatch["evaluation"]["select_k"] += 1
            with self.assertRaisesRegex(ValueError, "evaluation.select_k"):
                reuse_frozen(source, target, mismatch, data, "new")
            with self.assertRaisesRegex(ValueError, "inputs.json"):
                check_frozen_source(source, self.config, {**inputs, "queries_sha256": "other"})
            self.assertFalse(target.exists())
            receipt = reuse_frozen(source, target, {**self.config, "scoring": "pooled"}, data, "new")
            self.assertEqual(receipt["source_sha256"], file_sha256(origin))
            self.assertEqual(receipt["new_identity"], "new")
            with np.load(target, allow_pickle=False) as actual:
                self.assertEqual(actual["identity"].item(), "new")
                for key, value in arrays.items():
                    self.assertEqual(actual[key].dtype, value.dtype)
                    self.assertEqual(actual[key].tobytes(), value.tobytes())
            self.assertEqual(reuse_frozen(source, target, self.config, data, "new"), receipt)
            with self.assertRaisesRegex(ValueError, "identity"):
                reuse_frozen(source, target, self.config, data, "other")
