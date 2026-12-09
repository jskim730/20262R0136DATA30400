"""Leading-review scoring of the archived Stage 1 checkpoint."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.retrieval.archives import LeadingReviews
from review_matching.retrieval.stage1_model import score_tile


class FakeCache:
    tile = 4

    def __init__(self, reviews, mask, products, doc_mask):
        self.reviews, self.mask, self.products, self.doc_mask = reviews, mask, products, doc_mask

    def queries(self, rows):
        return self.reviews[rows], self.mask[rows]

    def score(self, reviews, query_mask, selection):
        return score_tile(reviews, query_mask, self.products[selection], self.doc_mask[selection])


class LeadingReviewsTests(unittest.TestCase):
    def test_padded_repeats_do_not_change_the_three_review_average(self):
        torch.manual_seed(0)
        real = torch.randn(1, 3, 2, 4)
        padded = torch.cat((real, real[:, :2]), dim=1)
        mask = torch.ones(1, 5, 2, dtype=torch.bool)
        products, doc_mask = torch.randn(3, 2, 4), torch.ones(3, 2, dtype=torch.bool)
        cache = LeadingReviews(FakeCache(padded, mask, products, doc_mask), 3)
        reviews, query_mask = cache.queries([0])
        scored = cache.score(reviews, query_mask, slice(0, 3))
        per_review = torch.stack([score_tile(real[:, [j, j, j]], mask[:, :3], products, doc_mask)
                                  for j in range(3)], dim=-1)
        torch.testing.assert_close(scored, per_review.mean(-1))
        self.assertFalse(torch.allclose(scored, FakeCache(padded, mask, products, doc_mask).score(
            padded, mask, slice(0, 3))))
        with self.assertRaises(ValueError):
            LeadingReviews(cache, 2)


if __name__ == "__main__":
    unittest.main()
