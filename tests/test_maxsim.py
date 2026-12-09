"""Check MaxSim masking and scoring against a direct reference."""

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from review_matching.retrieval.maxsim import maxsim_scores, top3_reviews


class MaxSimTests(unittest.TestCase):
    def test_negative_matches_padding_and_review_length(self):
        query = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.], [1., 0.], [0., 1.]])
        lengths = [2, 1, 1, 1, 1]
        products = torch.tensor([[[-1., 0.], [0., 0.]], [[0., -1.], [1., 0.]]])
        mask = torch.tensor([[True, False], [True, True]])
        actual = maxsim_scores(query, lengths, products, mask)
        expected = torch.stack([torch.stack([
            (review @ product[valid].T).max(dim=-1).values.mean()
            for review in query.split(lengths)]) for product, valid in zip(products, mask)])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(top3_reviews(actual), torch.tensor([-1. / 6., 5. / 6.]))


if __name__ == "__main__":
    unittest.main()
