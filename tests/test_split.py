"""Stratified development split: exact size, disjoint and reproducible."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from review_matching.data.split import stratified_split


class CategoryHierarchyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.config = {"model": {"head_hidden_dim": 12, "head_dropout": 0.1},
                       "methods": {"conditional": {"ancestor_weight": 0., "level_weights": [1., 1., 1.]},
                                   "marginal": {"ancestor_weight": 0.5, "level_weights": [1., 1., 1.]}}}


    def test_stratification_exact_disjoint_reproducible(self):
        labels = np.repeat(np.arange(4), [20, 21, 34, 55])
        split = stratified_split(labels, 17, 42)
        self.assertEqual(split, stratified_split(labels, 17, 42))
        self.assertEqual(len(split["valid"]), 17)
        self.assertFalse(set(split["train"]) & set(split["valid"]))
        self.assertEqual(sorted(split["train"] + split["valid"]), list(range(len(labels))))
        for rows in split.values():
            self.assertEqual(len(np.unique(labels[rows])), 4)
        with self.assertRaises(ValueError):
            stratified_split([0, 0, 1], 1, 42)

if __name__ == "__main__":
    unittest.main()
