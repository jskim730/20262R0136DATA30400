"""Δ auxiliary loss for overlap-aware training (docs/overlap_aware_training_design.md §4.1).

Δ(q, d) = s(q, d, r_d) − sg[s(q, d)]: how much a candidate's attached training reviews raise its score.
In a group whose gold is attached and that has attached negatives, the gold's attachment should raise
its score more than any negative's does:

    L_overlap = mean over the top attached negatives j of softplus(Δ_j − Δ⁺)

Per group i the training loss is L_rank,i + λ · I_i · L_overlap,i; the update averages over all groups,
so the overlap term enters the existing accumulation as a sum over active groups.
"""

import math

import torch
import torch.nn.functional as F

from ..common.training import capture_rng, restore_rng


def delta_loss(attached_gold, attached_negatives, bare_gold, bare_negatives):
    """Unweighted overlap loss of one group; bare scores must already be detached."""
    delta_gold = attached_gold - bare_gold
    delta_negatives = attached_negatives - bare_negatives
    return F.softplus(delta_negatives - delta_gold).mean(), delta_gold, delta_negatives


def select_negatives(logits, labels, attached, count):
    """Per group: the attached negatives with the highest attached score (at most `count`), or [] if the
    gold is bare or no negative is attached. `logits` [B, k] (detached), `attached` [B, k] bool."""
    chosen = []
    for row, label, flags in zip(logits.tolist(), labels.tolist(), attached, strict=True):
        if not flags[label]:
            chosen.append([])
            continue
        candidates = [j for j in range(len(row)) if j != label and flags[j]]
        candidates.sort(key=lambda j: (-row[j], j))
        chosen.append(candidates[:count])
    return chosen


def subset_parameters(model):
    """Classifier head and last encoder layer: where the two terms' gradient directions are compared."""
    modules = [getattr(model, "classifier", None), getattr(model, "head", None)]
    layers = getattr(model.base_model, "layers", None)
    if layers is not None and len(layers):
        modules.append(layers[-1])
    return [p for module in modules if module is not None for p in module.parameters() if p.requires_grad]


class OverlapAuxiliary:
    def __init__(self, pairs, weight, top_negatives):
        if not (weight > 0 and math.isfinite(weight)) or top_negatives < 1:
            raise ValueError("Overlap loss needs a positive weight and at least one negative")
        self.pairs, self.weight, self.top_negatives = pairs, float(weight), int(top_negatives)
        self.stats = {}
        self.gradients = None

    def _add(self, key, value):
        self.stats[key] = self.stats.get(key, 0) + value

    def take_stats(self):
        stats, self.stats = self.stats, {}
        return stats

    def record_rank(self, value, groups):
        self._add("overlap_rank_loss_sum", value)
        self._add("overlap_groups", groups)

    def bare_scores(self, model, specs, device, precision):
        """Scores without references, in eval mode (no dropout) and without gradients; RNG restored."""
        from .training import amp
        encoded = [tokens for tokens, _ in self.pairs.encoder.encode(specs)]
        batch = self.pairs.encoder.tokenizer.pad(encoded, padding=True, return_tensors="pt").to(device)
        state = capture_rng()
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad(), amp(device, precision):
                values = model(**batch).logits
        finally:
            model.train(was_training)
            restore_rng(state)
        if values.shape != (len(specs), 1):
            raise ValueError("Expected one scalar logit per bare pair")
        return values[:, 0].float()

    def __call__(self, model, logits, labels, device, precision):
        """λ-weighted sum of the overlap loss over this microbatch's active groups, or None."""
        specs = self.pairs.last_specs
        width = logits.shape[1]
        if len(specs) != logits.numel():
            raise ValueError("Overlap loss needs the specs of the scored microbatch")
        attached = [[bool(specs[b * width + j][-1]) for j in range(width)] for b in range(logits.shape[0])]
        chosen = select_negatives(logits.detach(), labels, attached, self.top_negatives)
        active = [b for b, negatives in enumerate(chosen) if negatives]
        if not active:
            return None
        bare_specs, slots = [], []
        for b in active:
            label = int(labels[b])
            for j in [label, *chosen[b]]:
                query, item, query_reviews, _, _ = specs[b * width + j]
                slots.append((b, j))
                bare_specs.append((query, item, query_reviews, -1, ()))
        bare = self.bare_scores(model, bare_specs, device, precision)
        lookup = {slot: bare[i] for i, slot in enumerate(slots)}
        total = logits.new_zeros(())
        for b in active:
            label = int(labels[b])
            negatives = chosen[b]
            loss, delta_gold, delta_negatives = delta_loss(
                logits[b, label], logits[b, negatives], lookup[b, label],
                torch.stack([lookup[b, j] for j in negatives]))
            total = total + loss
            self._add("overlap_loss_sum", float(loss.detach()))
            self._add("overlap_delta_positive_sum", float(delta_gold.detach()))
            self._add("overlap_delta_negative_sum", float(delta_negatives.detach().mean()))
            self._add("overlap_active_groups", 1)
            self._add("overlap_bare_pairs", 1 + len(negatives))
        return self.weight * total

    def probe_gradients(self, model, rank, overlap):
        """Accumulate both terms' gradients on a parameter subset (diagnostic updates only)."""
        params = subset_parameters(model)
        if self.gradients is None:
            self.gradients = [[torch.zeros_like(p) for p in params] for _ in range(2)]
        for store, term in zip(self.gradients, (rank, overlap), strict=True):
            if term is None:
                continue
            grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
            for buffer, grad in zip(store, grads, strict=True):
                if grad is not None:
                    buffer += grad.detach()

    def gradient_summary(self):
        if self.gradients is None:
            return {}
        rank, overlap = (torch.cat([g.flatten().float() for g in store]) for store in self.gradients)
        self.gradients = None
        rank_norm, overlap_norm = float(rank.norm()), float(overlap.norm())
        cosine = float(rank @ overlap / (rank_norm * overlap_norm)) if rank_norm and overlap_norm else 0.0
        return {"subset_rank_gradient_norm": rank_norm, "subset_overlap_gradient_norm": overlap_norm,
                "subset_gradient_cosine": cosine}
