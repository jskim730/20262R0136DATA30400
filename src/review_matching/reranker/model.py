"""Load the pinned public ModernBERT reranker and score candidate blocks."""

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification


def text_lengths(tokenizer, texts):
    lengths = []
    for start in range(0, len(texts), 256):
        encoded = tokenizer(texts[start:start + 256], add_special_tokens=False,
                            truncation=False, verbose=False, return_length=True)
        lengths.extend(encoded["length"])
    return np.asarray(lengths, dtype=np.int32)


def score_block(model, tokenizer, queries, documents, max_length, batch_size, device):
    encoded = tokenizer(queries, documents, truncation="longest_first", max_length=max_length)
    lengths = [len(ids) for ids in encoded["input_ids"]]
    scores = np.empty(len(queries), dtype=np.float32)
    order = np.argsort(lengths, kind="stable")
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            selected = order[start:start + batch_size]
            features = [{key: values[i] for key, values in encoded.items()} for i in selected]
            batch = tokenizer.pad(features, padding=True, return_tensors="pt").to(device)
            logits = model(**batch).logits
            if logits.shape != (len(selected), 1):
                raise ValueError("Reranker must emit one logit per query-product pair")
            scores[selected] = logits[:, 0].float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Reranker returned a nonfinite score")
    return scores


def load_reranker(snapshot, dtype, device, **model_options):
    model = AutoModelForSequenceClassification.from_pretrained(
        snapshot, local_files_only=True, dtype=dtype, **model_options)
    if (model.config.model_type == "modernbert" and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] < 7):
        # ModernBERT can select Triton even when the CUDA device predates Volta.
        model.config.reference_compile = False
    return model.to(device).eval()
