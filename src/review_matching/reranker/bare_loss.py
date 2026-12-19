"""B1 continues R2 using the A0 groups and an extra within-bare comparison."""

import math

import torch
import torch.nn.functional as F

from .continuation_pairs import ContinuationPairs
from .training import pair_loss


def validate_bare_loss(weight, top_negatives):
    if not (math.isfinite(weight) and weight > 0 and type(top_negatives) is int and top_negatives > 0):
        raise ValueError("Expected positive bare loss weight and positive integer negative count")


def bare_penalty(logits, labels, bare, top_negatives):
    """Summed per-group mean softplus over at most K wrong bare products, scores [B, G]."""
    if logits.ndim != 2 or labels.shape != logits.shape[:1] or bare.shape != logits.shape:
        raise ValueError("Expected aligned logits, labels and bare flags")
    gold = labels[:, None]
    eligible = bare & bare.gather(1, gold)
    eligible.scatter_(1, gold, False)
    # Mask before selection, but gather the original finite scores for the differentiable loss.
    indices = logits.detach().masked_fill(~eligible, -torch.inf).topk(
        min(top_negatives, logits.shape[1] - 1), dim=1).indices
    selected = eligible.gather(1, indices)
    gaps = logits.gather(1, indices) - logits.gather(1, gold)
    terms = F.softplus(gaps).masked_fill(~selected, 0.)
    return (terms.sum(1) / selected.sum(1).clamp_min(1)).sum()


class BarePairs(ContinuationPairs):
    def __init__(self, *args, bare_loss, **kwargs):
        super().__init__(*args, **kwargs)
        validate_bare_loss(**bare_loss)
        self.options = bare_loss

    def batch(self, *args, **kwargs):
        batch, labels, clipped = super().batch(*args, **kwargs)
        # Use actual CE inputs. At k=5 even a bank product lacks a reference under A0.
        self.bare = torch.tensor([not spec[-1] for spec in self.last_specs],
                                 device=labels.device).reshape(len(labels), -1)
        return batch, labels, clipped

    def profile(self, store):
        super().profile(store)
        width = self.bare.shape[1]
        for i in range(0, len(self.last_profiles), width):
            group = self.last_profiles[i:i + width]
            if any(kind == "positive" and not refs for kind, refs, _ in group):
                n = sum(kind == "negative" and not refs for kind, refs, _ in group)
                counts = store.setdefault("bare_gold_by_bare_negatives", {})
                counts[str(n)] = counts.get(str(n), 0) + 1

    def group_loss(self, logits, labels):
        rank = pair_loss(logits, labels, "listwise_ce")
        extra = bare_penalty(logits, labels, self.bare, self.options["top_negatives"])
        return rank + self.options["weight"] * extra
