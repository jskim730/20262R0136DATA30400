"""Build short product windows from exactly the tokens available to the baseline."""

from collections import Counter

import numpy as np

from .encoder_data import product_text
from .encoder_gpu import token_statistics


def window_features(tokenizer, title_ids, body_ids, max_length, placeholder):
    """Split the content in order. Keep SimLM's title/body segments in each window."""
    paired = title_ids is not None
    title_ids = [] if title_ids is None else title_ids
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=paired)
    if budget <= len(placeholder):
        raise ValueError("Chunk length leaves no room for product content")

    content = title_ids + body_ids
    start = 0
    while start < len(content):
        end = start + budget
        if paired:
            if start >= len(title_ids):
                end -= len(placeholder)
            first = content[start:min(end, len(title_ids))] or placeholder
            second = content[max(start, len(title_ids)):end]
        else:
            first, second = content[start:end], None
        ids = tokenizer.build_inputs_with_special_tokens(first, second)
        yield {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "token_type_ids": tokenizer.create_token_type_ids_from_sequences(first, second),
        }
        start = end


def prepare_catalog_chunks(tokenizer, catalog, fields, pair_title, baseline_length, chunk_length,
                           tokenize_batch_size):
    """Return flat window features and the catalog position of each window."""
    if pair_title and "title" not in fields:
        raise ValueError("Title-pair encoding requires the title field")
    body_fields = tuple(field for field in fields if field != "title") if pair_title else fields
    placeholder = tokenizer("-", add_special_tokens=False)["input_ids"] if pair_title else []
    features = {key: [] for key in ("input_ids", "attention_mask", "token_type_ids")}
    lengths, owners, counts = [], [], []
    for start in range(0, len(catalog), tokenize_batch_size):
        rows = catalog[start:start + tokenize_batch_size]
        bodies = [product_text(row, body_fields) for row in rows]
        if pair_title:
            titles = [row["title"].strip() or "-" for row in rows]
            batch = tokenizer(titles, text_pair=bodies, max_length=baseline_length,
                              truncation=True, padding=False)
        else:
            batch = tokenizer([body or "-" for body in bodies], max_length=baseline_length,
                              truncation=True, padding=False)
        for i, ids in enumerate(batch["input_ids"]):
            if len(ids) <= chunk_length:
                windows = [{key: batch[key][i] for key in features}]
            else:
                sequence = batch.sequence_ids(i)
                first = [token for token, segment in zip(ids, sequence) if segment == 0]
                second = [token for token, segment in zip(ids, sequence) if segment == 1]
                windows = list(window_features(
                    tokenizer, first if pair_title else None, second if pair_title else first,
                    chunk_length, placeholder))
            counts.append(len(windows))
            for window in windows:
                for key in features:
                    features[key].append(window[key])
                owners.append(start + i)
                lengths.append(len(window["input_ids"]))
    lengths = np.asarray(lengths, dtype=np.int64)
    if not len(lengths) or lengths.max() > chunk_length or min(counts) < 1:
        raise ValueError("Every product must have at least one window within the chunk budget")
    stats = {
        "product_chunk_length": chunk_length, "product_content_limit": baseline_length,
        "products": len(catalog), "windows": len(lengths),
        "products_with_multiple_windows": sum(count > 1 for count in counts),
        "windows_per_product_histogram": dict(sorted(Counter(counts).items())),
        "window_lengths": token_statistics(lengths, chunk_length),
    }
    return features, lengths, np.asarray(owners, dtype=np.int64), stats
