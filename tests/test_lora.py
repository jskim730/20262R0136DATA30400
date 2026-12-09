"""Top-2 review aggregation score and listwise loss used by Stage 1 training."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.retrieval.lora import listwise_loss, retrieval_scores

import torch


class LoRATests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
