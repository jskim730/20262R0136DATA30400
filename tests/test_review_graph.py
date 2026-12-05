"""Checks for sparse review-edge aggregation and fixed-pool ranking."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.review_graph import coverage, propagate
from review_matching.review_graph_ranking import CandidateGNN, CandidateMLP


class ReviewGraphTests(unittest.TestCase):
    def test_edges_aggregate_and_keep_catalog_order_in_ties(self):
        items, weights, support = propagate(np.array([1., 1.]), np.array([[9, 6], [6, 9]]), 60)
        np.testing.assert_array_equal(items, [6, 9])
        np.testing.assert_array_equal(support, [2, 2])
        np.testing.assert_allclose(weights, 1 / 61 + 1 / 62)
        empty = propagate(np.empty(0), np.empty((0, 2), dtype=np.int32), 60)
        self.assertTrue(all(len(values) == 0 for values in empty))

    def test_append_and_replace_share_new_candidates(self):
        base, tail = np.array([10, 20, 30]), np.array([40, 50])
        self.assertEqual(coverage(base, tail, 30, [10, 70]), (1, (True, True, False)))
        self.assertEqual(coverage(base, tail, 70, [10, 70]), (1, (False, True, True)))
        self.assertEqual(coverage(base, tail, 40, [10, 70]), (1, (True, False, False)))
        self.assertEqual(coverage(base, tail, 30, [10, 30]), (0, (True, True, True)))

    def test_forward_backward_for_same_slots_and_masked_edges(self):
        torch.manual_seed(42)
        features = torch.randn(2, 5, 8)
        edges = torch.zeros(2, 5, 3, 5)
        edges[..., 0, :] = torch.tensor([1., 1., 0.5, 1., 1.])
        for model in (CandidateMLP(3, 8, 12, True), CandidateGNN(8, 8, True)):
            logits = model(features, edges)
            self.assertEqual(logits.shape, (2, 5))
            logits.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        gnn = CandidateGNN(8, 8, True).eval()
        padded = torch.cat((edges, torch.zeros(2, 5, 6, 5)), dim=-2)
        torch.testing.assert_close(gnn(features, edges), gnn(features, padded))
        reference = gnn.query_to_reference(edges[..., (0, 3)]).relu()
        messages = []
        for relation, transform in zip((1, 2, 4), gnn.reference_to_item, strict=True):
            weight = edges[..., relation:relation+1]
            message = transform(torch.cat((reference, weight), dim=-1)).relu()
            messages.append((message * weight).sum(dim=-2))
        expected = gnn.readout(torch.cat((features, sum(messages)), dim=-1)).squeeze(-1)
        torch.testing.assert_close(gnn(features, edges), expected)


if __name__ == "__main__":
    unittest.main()
