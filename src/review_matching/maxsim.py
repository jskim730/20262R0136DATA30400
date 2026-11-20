"""Token-level scoring for five reviews and a shared set of product candidates."""

import torch


def maxsim_scores(query_tokens, review_lengths, product_tokens, product_mask):
    """Score packed [sum(Lq), D] reviews against padded [K, Ld, D] products.

    Each query token contributes its best cosine over valid document tokens.
    Average within each review so the existing Top-3 review aggregation does
    not preferentially select longer reviews. Return [K, 5] in float32.
    """
    if (query_tokens.ndim != 2 or product_tokens.ndim != 3
            or query_tokens.shape[-1] != product_tokens.shape[-1]
            or product_mask.shape != product_tokens.shape[:2]
            or product_mask.dtype != torch.bool or len(review_lengths) != 5
            or min(review_lengths) < 1 or sum(review_lengths) != len(query_tokens)):
        raise ValueError("Incompatible MaxSim inputs")
    # [K, sum(Lq), Ld]. Mask before max so padding cannot beat negative matches.
    similarities = torch.matmul(query_tokens, product_tokens.transpose(1, 2))
    maxima = similarities.masked_fill(~product_mask[:, None, :], -torch.inf).amax(dim=-1).float()
    return torch.stack([part.mean(dim=1) for part in maxima.split(review_lengths, dim=1)], dim=1)


def top3_reviews(scores):
    """Keep the three highest scoring reviews independently for each product."""
    return scores.topk(3, dim=-1).values.mean(dim=-1)
