"""Taxonomy splitting and hierarchical probability/loss mathematics."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from review_matching import category_hierarchy as cp

PATHS = [("A", "a", "same", "x"), ("A", "a", "same", "y"),
         ("B", "b", "same", "x"), ("B", "c", "other", "z")]


class CategoryHierarchyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.config = {"model": {"head_hidden_dim": 12, "head_dropout": 0.1},
                       "methods": {"conditional": {"ancestor_weight": 0., "level_weights": [1., 1., 1.]},
                                   "marginal": {"ancestor_weight": 0.5, "level_weights": [1., 1., 1.]}}}


    def test_stratification_exact_disjoint_reproducible(self):
        labels = np.repeat(np.arange(4), [20, 21, 34, 55])
        split = cp.stratified_split(labels, 17, 42)
        self.assertEqual(split, cp.stratified_split(labels, 17, 42))
        self.assertEqual(len(split["valid"]), 17)
        self.assertFalse(set(split["train"]) & set(split["valid"]))
        self.assertEqual(sorted(split["train"] + split["valid"]), list(range(len(labels))))
        for rows in split.values():
            self.assertEqual(len(np.unique(labels[rows])), 4)
        with self.assertRaises(ValueError):
            cp.stratified_split([0, 0, 1], 1, 42)

    def test_conditional_joint_matches_independent_path_enumeration(self):
        taxonomy = cp.PathTaxonomy(PATHS)
        head = cp.PathHead(7, taxonomy, self.config["model"], "conditional").eval()
        hidden = torch.randn(3, 7, requires_grad=True)
        joint = head(hidden)
        raw = [layer(head.trunk(hidden)) for layer in head.outputs]
        for leaf in range(4):
            expected = torch.ones(3)
            for depth in range(4):
                node = taxonomy.leaf_prefix[leaf, depth]
                parent = taxonomy.parents[depth][node]
                siblings = np.flatnonzero(taxonomy.parents[depth] == parent)
                local_slot = int(np.flatnonzero(siblings == node)[0])
                expected = expected * raw[depth][:, siblings].softmax(1)[:, local_slot]
            torch.testing.assert_close(joint[:, leaf].exp(), expected)
        torch.testing.assert_close(joint.exp().sum(1), torch.ones(3))
        cp.PathHead.loss(head, joint, torch.tensor([0, 2, 3]), self.config["methods"]["conditional"])[0].backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertGreater(float(hidden.grad.abs().sum()), 0)

    def test_ancestor_loss_matches_probability_sums_and_backpropagates(self):
        taxonomy = cp.PathTaxonomy(PATHS)
        head = cp.PathHead(7, taxonomy, self.config["model"], "marginal")
        raw = torch.randn(3, 4, requires_grad=True)
        log_probs = raw.log_softmax(1)
        targets = torch.tensor([0, 1, 3])
        loss, leaf, ancestor = head.loss(log_probs, targets, self.config["methods"]["marginal"])
        direct = []
        for d in range(3):
            masses = torch.stack([log_probs.exp()[:, taxonomy.leaf_prefix[:, d] == i].sum(1)
                                  for i in range(taxonomy.sizes[d])], dim=1)
            direct.append(-masses[torch.arange(3), head.leaf_prefix[targets, d]].log().mean())
        torch.testing.assert_close(ancestor, sum(direct) / 3)
        torch.testing.assert_close(loss, leaf + 0.5 * ancestor)
        zero_spec = {**self.config["methods"]["marginal"], "ancestor_weight": 0.}
        torch.testing.assert_close(head.loss(log_probs, targets, zero_spec)[0], leaf)
        loss.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertGreater(float(raw.grad.abs().sum()), 0)

if __name__ == "__main__":
    unittest.main()
