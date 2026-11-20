"""Same-checkpoint E5-LoRA pooling vs MaxSim on immutable dense candidates."""

from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from .dense import paired_comparison, rank_metrics
from .dense_experiment import check_hashes, read_json, write_json
from .encoder_data import file_sha256, product_text, query_texts
from .encoder_gpu import prepare_texts, token_statistics
from .encoding import EncoderConfig, TextEncoder, unit_vectors
from .maxsim import maxsim_scores, top3_reviews


METHODS = ("archived_dense", "same_pass_mean", "maxsim")


def load_bundle(root):
    manifest = read_json(root / "maxsim_manifest.json")
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported MaxSim input bundle")
    check_hashes(root, manifest["sha256"])
    config = read_json(root / "configs/maxsim_colab.json")
    products = read_json(root / "input/products.json")
    queries = read_json(root / "input/queries.json")
    with np.load(root / "input/candidates.npz", allow_pickle=False) as source:
        arrays = dict(source.items())
    candidates, scores = arrays["candidates"], arrays["dense"]
    product_rows, query_rows, gold = (arrays[key] for key in ("product_rows", "query_rows", "gold"))
    counts = manifest["counts"]
    n, k = len(queries), config["candidate_count"]
    if (k < 10 or k != counts["candidates"] or n != counts["valid"] + counts["outer"] or candidates.shape != (n, k)
            or scores.shape != (n, k) or not np.isfinite(scores).all()
            or len(products) != len(product_rows) or len(products) != counts["products"]
            or np.any(candidates < 0) or np.any(candidates >= len(products))
            or np.any(np.diff(np.sort(candidates, axis=1), axis=1) <= 0)
            or np.any(np.diff(product_rows) <= 0) or len(np.unique(query_rows)) != n
            or any(array.shape != (n,) for array in (query_rows, gold, arrays["dense_ranks"]))):
        raise ValueError("Incompatible candidate bundle arrays")
    canonical = product_rows[candidates]
    expected_ranks = np.minimum(arrays["dense_ranks"], k + 1)
    if not np.array_equal(candidate_ranks(scores, canonical, gold), expected_ranks):
        raise ValueError("Archived scores and candidate ranks disagree")
    return manifest, config, products, queries, arrays


def candidate_ranks(scores, candidates, gold):
    """1-based ranks with catalog-order ties and a miss at K+1."""
    hits = candidates == gold[:, None]
    rows = np.arange(len(scores))
    truth = scores[rows, hits.argmax(axis=1)][:, None]
    better = (scores > truth) | ((scores == truth) & (candidates < gold[:, None]))
    return np.where(hits.any(axis=1), 1 + better.sum(axis=1), scores.shape[1] + 1).astype(np.int32)


def load_encoder(root, settings, cache_dir):
    from peft import PeftModel

    encoder = TextEncoder.load(settings, cache_dir)
    encoder.backbone = PeftModel.from_pretrained(encoder.backbone, root / "input/adapter", is_trainable=False)
    return encoder.eval().requires_grad_(False)


def encode_batch(encoder, features, rows):
    records = [{key: values[int(i)] for key, values in features.items()} for i in rows]
    tokens = encoder.tokenizer.pad(records, padding=True, pad_to_multiple_of=8, return_tensors="pt")
    tokens = {key: value.to(encoder.settings.device) for key, value in tokens.items()}
    mask = tokens["attention_mask"].bool()
    hidden = encoder.backbone(**tokens).last_hidden_state.float()
    # Match TextEncoder.forward: the pooling includes all attended positions.
    pooled = unit_vectors(hidden.masked_fill(~mask.unsqueeze(-1), 0).sum(dim=1) / mask.sum(dim=1, keepdim=True))
    packed = unit_vectors(hidden[mask]).to(getattr(torch, encoder.settings.dtype))
    return pooled.cpu().numpy(), packed.cpu().numpy()


def encode_records(encoder, features, lengths, batch_size):
    order = np.argsort(lengths, kind="stable")
    offset = 0
    while offset < len(order):
        rows = order[offset:offset + batch_size]
        try:
            pooled, packed = encode_batch(encoder, features, rows)
        except torch.cuda.OutOfMemoryError:
            if len(rows) == 1:
                raise
            batch_size = max(1, len(rows) // 2)
        else:
            yield rows, pooled, packed
            offset += len(rows)
            continue
        # Release the failed batch after its traceback has gone out of scope.
        torch.cuda.empty_cache()
        print(f"Encoder CUDA OOM, retrying with batch {batch_size}", flush=True)


def encode_products(encoder, texts, config, folder, dimension):
    settings = encoder.settings
    features, full = prepare_texts(encoder.tokenizer, texts, settings.passage_prefix,
                                   settings.max_length, config["tokenize_batch"])
    lengths = np.minimum(full, settings.max_length)
    offsets = np.concatenate(([0], lengths.cumsum()))
    dtype = np.dtype(settings.dtype)
    needed = int(offsets[-1]) * dimension * dtype.itemsize
    if shutil.disk_usage(folder).free < needed + 64 * 2**20:
        raise RuntimeError(f"Product token cache needs {needed / 2**30:.2f} GiB on local disk")
    print(f"Encoding {len(texts):,} unique products into a {needed / 2**30:.2f} GiB local cache", flush=True)
    tokens = np.memmap(folder / "products.bin", mode="w+", dtype=dtype, shape=(int(offsets[-1]), dimension))
    pooled = np.empty((len(texts), dimension), dtype=np.float32)
    done, last_log = 0, time.perf_counter()
    for rows, means, packed in encode_records(encoder, features, lengths, config["encoder_batch"]):
        pooled[rows] = means
        boundaries = np.cumsum(lengths[rows][:-1])
        for row, value in zip(rows, np.split(packed, boundaries)):
            tokens[offsets[row]:offsets[row + 1]] = value
        done += len(rows)
        if time.perf_counter() - last_log >= 30 or done == len(texts):
            print(f"Encoded products {done:,}/{len(texts):,}", flush=True)
            last_log = time.perf_counter()
    tokens.flush()
    stats = {**token_statistics(full, settings.max_length), "cache_bytes": needed}
    return tokens, offsets, pooled, stats


def encode_query_block(encoder, queries, config):
    settings = encoder.settings
    features, full = prepare_texts(encoder.tokenizer, query_texts(queries, "per_review"),
                                   settings.query_prefix, settings.max_length, config["tokenize_batch"])
    lengths = np.minimum(full, settings.max_length)
    pooled = np.empty((len(lengths), encoder.backbone.config.hidden_size), dtype=np.float32)
    token_rows = [None] * len(lengths)
    for rows, means, packed in encode_records(encoder, features, lengths, config["encoder_batch"]):
        pooled[rows] = means
        for row, value in zip(rows, np.split(packed, np.cumsum(lengths[rows][:-1]))):
            token_rows[row] = value
    return pooled.reshape(len(queries), 5, -1), token_rows, full


def score_products(query, lengths, products, offsets, rows):
    product_lengths = offsets[rows + 1] - offsets[rows]
    padded = np.zeros((len(rows), product_lengths.max(), products.shape[1]), dtype=products.dtype)
    for i, row in enumerate(rows):
        padded[i, :product_lengths[i]] = products[offsets[row]:offsets[row + 1]]
    mask = np.arange(padded.shape[1]) < product_lengths[:, None]
    product_tensor = torch.from_numpy(padded).to(query.device)
    valid = torch.from_numpy(mask).to(query.device)
    return top3_reviews(maxsim_scores(query, lengths, product_tensor, valid)).cpu().numpy()


def score_query(query_mean, review_tokens, candidates, products, offsets, product_mean, device, batch_size):
    dense = top3_reviews(torch.from_numpy(product_mean[candidates]) @ torch.from_numpy(query_mean.T)).numpy()
    query = torch.from_numpy(np.concatenate(review_tokens)).to(device)
    lengths = [len(row) for row in review_tokens]
    order = np.argsort(offsets[candidates + 1] - offsets[candidates], kind="stable")
    output = np.empty(len(candidates), dtype=np.float32)
    start = 0
    while start < len(order):
        slots = order[start:start + batch_size]
        try:
            output[slots] = score_products(query, lengths, products, offsets, candidates[slots])
        except torch.cuda.OutOfMemoryError:
            if len(slots) == 1:
                raise
            batch_size = max(1, len(slots) // 2)
        else:
            start += len(slots)
            continue
        torch.cuda.empty_cache()
        print(f"MaxSim CUDA OOM, retrying with batch {batch_size}", flush=True)
    return dense, output


def atomic_npz(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def restore_progress(path, identity, n, k):
    if not path.exists():
        return np.full((2, n, k), np.nan, dtype=np.float32), 0, []
    with np.load(path, allow_pickle=False) as saved:
        values, done = saved["scores"], int(saved["completed"].item())
        if (saved["identity"].item() != identity or values.shape != (2, n, k) or not 0 <= done <= n
                or not np.isfinite(values[:, :done]).all() or not np.isnan(values[:, done:]).all()):
            raise ValueError("Checkpoint differs from this bundle, mode or runtime")
        return values, done, json.loads(saved["segments"].item())


def summarize(values, candidates, gold, counts, mode, config):
    ranks = {name: candidate_ranks(scores, candidates, gold) for name, scores in zip(METHODS, values)}
    scopes = {mode: slice(None)}
    if mode == "full":
        scopes = {"valid": slice(0, counts["valid"]), "outer": slice(counts["valid"], None)}
    results = {}
    for name, rows in scopes.items():
        scores = values[:, rows]
        k = scores.shape[-1]
        error = np.abs(scores[1] - scores[0])
        paired = {f"{a}_vs_{b}": paired_comparison(ranks[a][rows], ranks[b][rows], config["seed"],
                                                     config["bootstrap_samples"])
                  for a, b in (("maxsim", "same_pass_mean"), ("maxsim", "archived_dense"),
                               ("same_pass_mean", "archived_dense"))}
        results[name] = {"metrics": {key: rank_metrics(rank[rows], max_cutoff=k) for key, rank in ranks.items()},
                         "candidate_recall": float((ranks["archived_dense"][rows] <= k).mean()),
                         "paired": paired, "pooled_score_drift": {"mean_abs": float(error.mean()),
                                                                   "max_abs": float(error.max())}}
    return results, ranks


@torch.inference_mode()
def run(root, output, work_dir, cache_dir, mode, device_name="cuda"):
    manifest, config, products, queries, arrays = load_bundle(root)
    counts = manifest["counts"]
    n = {"smoke": config["smoke_queries"], "pilot": counts["pilot"], "full": len(queries)}[mode]
    if not 1 <= n <= len(queries):
        raise ValueError("Invalid experiment query count")
    k = counts["candidates"]
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    torch.set_float32_matmul_precision("highest")
    device = torch.device(device_name)
    precision = config["precision"] if device.type == "cuda" else "float32"
    if precision not in {"float16", "float32"}:
        raise ValueError("Use float16 or float32 for the local NumPy token cache")
    runtime = {"device": str(device), "precision": precision,
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "cuda": torch.version.cuda,
               "versions": {name: version(name) for name in ("torch", "transformers", "peft", "numpy")}}
    identity = json.dumps({"bundle_sha256": file_sha256(root / "maxsim_manifest.json"),
                           "mode": mode, **runtime}, sort_keys=True)
    output.mkdir(parents=True, exist_ok=True)
    progress = output / "scores_checkpoint.npz"
    saved, completed, segments = restore_progress(progress, identity, n, k)
    candidates = arrays["candidates"][:n]
    if completed < n:
        settings = replace(EncoderConfig.load(root / "input/encoder_config.json"),
                           device=str(device), dtype=precision)
        encoder = load_encoder(root, settings, cache_dir)
        if encoder.backbone.config.hidden_size != manifest["provenance"]["dimension"]:
            raise ValueError("Unexpected hidden dimension")
        used_products = np.unique(candidates[completed:])
        local = np.searchsorted(used_products, candidates[completed:])
        work_dir.mkdir(parents=True, exist_ok=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with TemporaryDirectory(dir=work_dir, prefix="maxsim-") as work:
            started = time.perf_counter()
            text = [product_text(products[i], settings.product_fields) for i in used_products]
            tokens, offsets, means, stats = encode_products(encoder, text, config, Path(work),
                                                           encoder.backbone.config.hidden_size)
            segment = {"from_query": completed, "through_query": completed, "products": stats,
                       "product_seconds": time.perf_counter() - started, "scoring_seconds": 0.,
                       "review_texts": 0, "truncated_reviews": 0}
            segments.append(segment)
            first, step = completed, config["checkpoint_queries"]
            for start in range(first, n, step):
                started = time.perf_counter()
                end = min(start + step, n)
                query_mean, token_rows, lengths = encode_query_block(encoder, queries[start:end], config)
                for i in range(end - start):
                    saved[:, start + i] = score_query(query_mean[i], token_rows[5*i:5*(i+1)],
                                                      local[start + i - first], tokens, offsets, means,
                                                      device, config["score_products_batch"])
                if not np.isfinite(saved[:, start:end]).all():
                    raise FloatingPointError("Non-finite candidate scores")
                segment["through_query"] = end
                segment["review_texts"] += len(lengths)
                segment["truncated_reviews"] += int((lengths > settings.max_length).sum())
                segment["scoring_seconds"] += time.perf_counter() - started
                if device.type == "cuda":
                    segment["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    segment["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                atomic_npz(progress, scores=saved, completed=end, identity=identity, segments=json.dumps(segments))
                rate = (end - first) / segment["scoring_seconds"]
                print(f"Queries {end:,}/{n:,} | {rate:.2f} queries/s | ETA {(n-end)/rate/60:.1f} min", flush=True)
            del tokens  # Close the local memmap before removing the temporary directory on Windows.
    canonical = arrays["product_rows"][candidates]
    gold = arrays["gold"][:n]
    scores = np.concatenate((arrays["dense"][None, :n], saved))
    metrics, ranks = summarize(scores, canonical, gold, counts, mode, config)
    result_file = output / "results.npz"
    atomic_npz(result_file, scores=scores, methods=np.asarray(METHODS), candidates=canonical,
               gold=gold, query_rows=arrays["query_rows"][:n], **ranks)
    summary = {"status": "complete", "mode": mode, "queries": n, "candidates": k,
               "bundle_sha256": file_sha256(root / "maxsim_manifest.json"), "runtime": runtime,
               "provenance": manifest["provenance"], "config": config, "splits": metrics, "segments": segments,
               "results_sha256": file_sha256(result_file)}
    tmp = output / "summary.tmp.json"
    write_json(tmp, summary)
    tmp.replace(output / "summary.json")
    return summary
