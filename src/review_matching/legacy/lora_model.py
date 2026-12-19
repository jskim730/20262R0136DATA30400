"""Shared E5 LoRA retrieval and a train-only conditional category auxiliary head."""

import torch
from torch import nn
from torch.nn import functional as F

from .encoding import TextEncoder, unit_vectors


class CategoryTree:
    """IDs represent full prefixes, so repeated node names remain distinct."""

    def __init__(self, paths):
        paths = sorted(set(tuple(p) for p in paths))
        if not paths or any(len(p) != 4 or any(not x for x in p) for p in paths):
            raise ValueError("Expected nonempty four-level taxonomy paths")
        self.paths = paths
        self.levels = [sorted({p[:d] for p in paths}) for d in range(1, 5)]
        self.lookup = [{p: i for i, p in enumerate(level)} for level in self.levels]
        self.masks = [torch.ones(1, len(self.levels[0]), dtype=torch.bool)]
        for depth in range(1, 4):
            mask = torch.zeros(len(self.levels[depth - 1]), len(self.levels[depth]), dtype=torch.bool)
            for child, path in enumerate(self.levels[depth]):
                mask[self.lookup[depth - 1][path[:-1]], child] = True
            if not mask.any(dim=1).all():
                raise ValueError("Taxonomy contains a childless internal node")
            self.masks.append(mask)

    @classmethod
    def from_text(cls, text):
        return cls([tuple(part.strip() for part in line.split(" > "))
                    for line in text.splitlines() if line.strip()])

    def labels(self, paths):
        result = []
        for path in paths:
            path = tuple(p.strip() for p in path.split(" > ")) if isinstance(path, str) else tuple(path)
            if path not in self.lookup[-1]:
                raise ValueError("Unknown full category path")
            result.append([lookup[path[:d + 1]] for d, lookup in enumerate(self.lookup)])
        return torch.tensor(result, dtype=torch.long)

    def description(self):
        return {"paths": [list(p) for p in self.paths],
                "classes_per_depth": [len(x) for x in self.levels],
                "max_children_per_depth": [int(m.sum(1).max()) for m in self.masks]}


class ConditionalCategoryHead(nn.Module):
    def __init__(self, dim, tree, hidden_dim=512, dropout=0.1, level_weights=(1., 1., 1., 1.)):
        super().__init__()
        if len(level_weights) != 4 or min(level_weights) < 0 or sum(level_weights) <= 0:
            raise ValueError("Category level weights must be nonnegative with positive sum")
        self.trunk = nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.outputs = nn.ModuleList(nn.Linear(hidden_dim, len(level)) for level in tree.levels)
        self.register_buffer("level_weights", torch.tensor(level_weights, dtype=torch.float32))
        for depth, mask in enumerate(tree.masks):
            self.register_buffer(f"children_{depth}", mask.clone())

    def forward(self, reviews, labels):
        """[B,5,D], gold prefix IDs [B,4] -> conditional path CE, four level CEs.

        Mean across all five reviews gives every review an auxiliary gradient.
        This mean is NOT the candidate-dependent Top-2 ranking operation.
        """
        if reviews.ndim != 3 or reviews.shape[1] != 5 or labels.shape != (len(reviews), 4):
            raise ValueError("Invalid category review/label shape")
        hidden = self.trunk(reviews.float().mean(1))
        losses = []
        for depth, output in enumerate(self.outputs):
            parents = torch.zeros_like(labels[:, 0]) if depth == 0 else labels[:, depth - 1]
            valid = getattr(self, f"children_{depth}")[parents]
            if not valid.gather(1, labels[:, depth:depth + 1]).all():
                raise ValueError("Target child does not belong to its gold parent")
            logits = output(hidden).float().masked_fill(~valid, -torch.inf)
            losses.append(F.cross_entropy(logits, labels[:, depth]))
        levels = torch.stack(losses)
        # Equal-depth MEAN, including zero-loss singleton branches. No class reweighting.
        loss = (levels * self.level_weights).sum() / self.level_weights.sum()
        return loss, levels


def retrieval_scores(reviews, products, aggregation):
    """[B,5,D] and [B,K,D] (training) or [C,D] (search) -> [B,K/C]."""
    if reviews.ndim != 3 or reviews.shape[1] != 5 or products.ndim not in (2, 3):
        raise ValueError("Invalid retrieval tensor shapes")
    if products.ndim == 3 and len(products) != len(reviews):
        raise ValueError("Candidate batch does not match queries")
    if aggregation == "mean":
        query = unit_vectors(reviews.float().mean(1))
        return (query[:, None] * products).sum(-1) if products.ndim == 3 else query @ products.T
    counts = {"max": 1, "top2": 2, "top3": 3, "top4": 4, "top5": 5}
    if aggregation not in counts:
        raise ValueError("Unknown review aggregation")
    individual = (torch.einsum("brd,bkd->brk", reviews.float(), products.float())
                  if products.ndim == 3 else reviews.float() @ products.float().T)
    return individual.topk(counts[aggregation], dim=1).values.mean(1)


def listwise_loss(scores, temperature):
    """One gold at column zero. Sampled-list CE, not a full-catalog softmax."""
    if temperature <= 0 or scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("Invalid listwise scores/temperature")
    return F.cross_entropy(scores.float() / temperature,
                           torch.zeros(len(scores), dtype=torch.long, device=scores.device))


def attach_lora(encoder, settings, gradient_checkpointing=True):
    from peft import LoraConfig, TaskType, get_peft_model
    encoder.backbone = get_peft_model(encoder.backbone, LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION, **settings))
    if gradient_checkpointing:
        # Non-reentrant checkpointing preserves gradients with frozen input embeddings.
        encoder.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [name for name, p in encoder.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError("Only LoRA weights should be trainable in the encoder")
    return encoder


class LoRARetriever(nn.Module):
    def __init__(self, encoder, tree, config):
        super().__init__()
        self.encoder = encoder
        self.config = config
        options = config["category"]
        self.category = (ConditionalCategoryHead(
            encoder.backbone.config.hidden_size, tree, options["hidden_dim"], options["dropout"],
            options["level_weights"]) if options["enabled"] else None)

    def losses(self, reviews, products, labels):
        scores = retrieval_scores(reviews, products, self.config["ranking"]["aggregation"])
        ranking = listwise_loss(scores, self.config["ranking"]["temperature"])
        category = ranking.new_zeros(())
        levels = ranking.new_zeros(4)
        if self.category is not None:
            category, levels = self.category(reviews, labels)
        loss = ranking + self.config["category"]["weight"] * category
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        return loss, ranking, category, levels

    def trainable_state(self):
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state(self, state):
        params = dict(self.named_parameters())
        expected = {name for name, p in params.items() if p.requires_grad}
        if set(state) != expected:
            raise ValueError("Checkpoint trainable parameter names differ")
        with torch.no_grad():
            for name, value in state.items():
                params[name].copy_(value)


def load_model(encoder_config, config, tree, cache_dir):
    encoder = TextEncoder.load(encoder_config, cache_dir)
    encoder = attach_lora(encoder, config["lora"], config["training"]["gradient_checkpointing"])
    return LoRARetriever(encoder, tree, config).to(encoder_config.device)
