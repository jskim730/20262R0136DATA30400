"""LoRA attachment, review-aggregation scores and listwise loss for the Contriever bi-encoder."""

import torch
from torch.nn import functional as F

from .encoding import unit_vectors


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
