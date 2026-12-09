"""Transformer text encoder with explicit batching; model weights run locally."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


@dataclass(frozen=True)
class EncoderConfig:
    model_id: str
    pooling: str
    query_prefix: str
    passage_prefix: str
    revision: str = "main"
    max_length: int = 512
    normalize: bool = True
    device: str = "cuda"
    dtype: str = "float32"
    batch_size: int = 16
    query_mode: str = "per_review"
    review_separator: str = "\n\n"
    product_fields: tuple = ("title", "store", "features", "description")
    attention_implementation: str | None = None

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id is required")
        if self.pooling not in {"mean", "cls"}:
            raise ValueError("Unsupported token pooling")
        if self.query_mode not in {"per_review", "concat"}:
            raise ValueError("Unsupported query_mode")
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("Unsupported dtype")
        if self.attention_implementation not in {None, "sdpa", "eager"}:
            raise ValueError("Unsupported attention implementation")
        if self.max_length < 3 or self.batch_size < 1:
            raise ValueError("max_length and batch_size must be positive")
        if not self.product_fields or len(set(self.product_fields)) != len(self.product_fields):
            raise ValueError("product_fields must be nonempty and unique")
        if set(self.product_fields) - {"title", "store", "features", "description"}:
            raise ValueError("Unsupported product field")

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if "product_fields" in values:
            values["product_fields"] = tuple(values["product_fields"])
        return cls(**values)

    def to_dict(self):
        return asdict(self)


def unit_vectors(vectors):
    """Normalize on the feature axis; reject zero/invalid vectors, no silent fix."""
    norms = vectors.norm(p=2, dim=-1, keepdim=True)
    if not torch.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError("Cannot normalize non-finite or zero vectors")
    return vectors / norms


class TextEncoder(nn.Module):
    def __init__(self, backbone, tokenizer, config, resolved_revision=None):
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.settings = config
        self.resolved_revision = resolved_revision
        limit = getattr(backbone.config, "max_position_embeddings", None)
        if limit is not None and config.max_length > limit:
            raise ValueError("Configured length exceeds model position limit")

    @classmethod
    def load(cls, config, cache_dir):
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; select the GPU kernel or explicitly configure cpu")
        if config.device == "cpu" and config.dtype != "float32":
            raise ValueError("Use float32 for the CPU validation path")
        # Pin tokenizer and weights to the same resolved Hub commit, even when
        # the input config uses main. Local checkpoints have no Hub commit.
        model_config = AutoConfig.from_pretrained(
            config.model_id, revision=config.revision, cache_dir=str(cache_dir), trust_remote_code=False)
        revision = getattr(model_config, "_commit_hash", None) or config.revision
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id, revision=revision, cache_dir=str(cache_dir), trust_remote_code=False)
        backbone = AutoModel.from_pretrained(
            config.model_id, config=model_config, revision=revision, cache_dir=str(cache_dir),
            trust_remote_code=False, use_safetensors=True,
            dtype=getattr(torch, config.dtype),
            **({"attn_implementation": config.attention_implementation}
               if config.attention_implementation is not None else {}))
        return cls(backbone, tokenizer, config, revision).to(config.device)

    def forward(self, features):
        """[B, L] tokens -> [B, D]; caller controls train/eval and autograd."""
        hidden = self.backbone(**features).last_hidden_state
        mask = features["attention_mask"].bool()
        if not mask.any(dim=1).all():
            raise ValueError("Token batch contains an empty attention mask")
        if self.settings.pooling == "cls":
            pooled = hidden[:, 0].float()
        else:
            # Attention-mask weighted mean; fp32 accumulation also for fp16 weights.
            pooled = hidden.float().masked_fill(~mask.unsqueeze(-1), 0).sum(dim=1)
            pooled = pooled / mask.sum(dim=1, keepdim=True)
        return unit_vectors(pooled) if self.settings.normalize else pooled

    def encode(self, texts, role):
        """Inference only: returns CPU float32 [N,D] and aggregate token statistics."""
        if role not in {"query", "passage"}:
            raise ValueError("role must be query or passage")
        if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Expected nonempty text inputs")
        prefix = self.settings.query_prefix if role == "query" else self.settings.passage_prefix
        device = next(self.parameters()).device
        lengths, batches = [], []
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                for start in range(0, len(texts), self.settings.batch_size):
                    batch = [prefix + t for t in texts[start:start + self.settings.batch_size]]
                    # Count actual model tokens (including prefix and special tokens).
                    full = self.tokenizer(batch, truncation=False, padding=False,
                                          return_attention_mask=False, verbose=False)
                    lengths.extend(len(ids) for ids in full["input_ids"])
                    tokens = self.tokenizer(batch, truncation=True, padding=True,
                                            max_length=self.settings.max_length, return_tensors="pt")
                    tokens = {k: v.to(device) for k, v in tokens.items()}
                    vectors = self(tokens)
                    if not torch.isfinite(vectors).all():
                        raise FloatingPointError("Encoder produced NaN or Inf")
                    batches.append(vectors.cpu().numpy())
        finally:
            self.train(was_training)
        lengths = np.asarray(lengths)
        truncated = lengths > self.settings.max_length
        stats = {
            "texts": len(texts), "tokens_before_truncation": int(lengths.sum()),
            "max_tokens": int(lengths.max()), "median_tokens": float(np.median(lengths)),
            "p95_tokens": float(np.percentile(lengths, 95)),
            "truncated_texts": int(truncated.sum()), "truncated_fraction": float(truncated.mean()),
            "tokens_removed": int(np.maximum(lengths - self.settings.max_length, 0).sum()),
        }
        return np.concatenate(batches, axis=0), stats


def load_encoder(model, config, device, dtype, batch_size, cache_dir, *, local_files_only=False):
    settings = EncoderConfig(
        model_id=model["model_id"], revision=model["revision"], pooling=model["pooling"],
        normalize=model["normalize"], query_prefix=model.get("query_prefix", ""),
        passage_prefix=model.get("passage_prefix", ""),
        max_length=config["max_length"], product_fields=tuple(config["product_fields"]),
        device=device, dtype=dtype, batch_size=batch_size,
    )
    hub = {"cache_dir": cache_dir, "trust_remote_code": False, "local_files_only": local_files_only}
    architecture = AutoConfig.from_pretrained(settings.model_id, revision=settings.revision, **hub)
    revision = architecture._commit_hash or settings.revision
    if architecture.model_type != "bert":
        raise ValueError("Expected the released BERT bi-encoder architecture")
    tokenizer_id = model.get("tokenizer_id", settings.model_id)
    tokenizer_revision = model.get("tokenizer_revision", revision)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, revision=tokenizer_revision, **hub)
    backbone, info = AutoModel.from_pretrained(
        settings.model_id, config=architecture, revision=revision, **hub,
        add_pooling_layer=False, use_safetensors=model["use_safetensors"], weights_only=True,
        dtype=getattr(torch, dtype), output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Checkpoint did not initialize the complete BERT backbone")
    return TextEncoder(backbone, tokenizer, settings, revision).to(device).eval()
