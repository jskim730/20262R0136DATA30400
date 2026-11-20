"""Length-bucketed encoder inference with measured CUDA batches and ordered outputs.

Tokenization stays on the host. Only padded integer tensors enter the GPU;
token mean pooling and L2 normalization remain TextEncoder.forward's operations.
"""

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch

from .data_contract import current_data_identity
from .encoder_data import file_sha256, load_source, product_text, query_texts
from .encoder_experiment import runtime_info, write_json
from .encoding import TextEncoder, mean_reviews
from .paths import PROJECT_ROOT, load_project_config, project_path


@dataclass(frozen=True)
class GPUEncodingConfig:
    precision: str = "auto"
    batch_candidates: tuple = (16, 32, 64, 128, 256)
    length_buckets: tuple = (64, 128, 256, 512)
    memory_limit_fraction: float = 0.85
    warmup_steps: int = 1
    probe_steps: int = 3
    tokenize_batch_size: int = 2048
    pad_to_multiple_of: int = 8
    progress_every: int = 100

    def __post_init__(self):
        if self.precision not in {"auto", "float32", "bfloat16", "float16"}:
            raise ValueError("Unsupported GPU precision")
        for values in (self.batch_candidates, self.length_buckets):
            if not values or any(not isinstance(v, int) or v < 1 for v in values):
                raise ValueError("Batch sizes and length buckets must be positive integers")
            if list(values) != sorted(set(values)):
                raise ValueError("Batch sizes and length buckets must be sorted and unique")
        if not 0 < self.memory_limit_fraction < 1:
            raise ValueError("Invalid memory limit fraction")
        if (self.warmup_steps < 1 or self.probe_steps < 1 or self.tokenize_batch_size < 1
                or self.pad_to_multiple_of < 1 or self.progress_every < 1):
            raise ValueError("GPU execution counts must be positive")
        if any(v % self.pad_to_multiple_of for v in self.length_buckets):
            raise ValueError("Bucket boundaries must be padding multiples")

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        for name in ("batch_candidates", "length_buckets"):
            if name in values:
                values[name] = tuple(values[name])
        return cls(**values)


def resolve_precision(config):
    if not torch.cuda.is_available() or not config.device.startswith("cuda"):
        raise RuntimeError("Measured encoder execution requires a CUDA GPU kernel")
    with torch.cuda.device(config.device):
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    return "bfloat16" if native_bf16 else "float32"


def verify_originals():
    manifest = json.loads((PROJECT_ROOT / "data/source_manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        path = PROJECT_ROOT / entry["path"]
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise ValueError("Original differs from source manifest: " + entry["path"])
    return len(manifest["files"])


def prepare_texts(tokenizer, texts, prefix, max_length, batch_size, *, text_pairs=None):
    """Tokenize in CPU chunks; preserve standard special tokens during truncation.

    Only overlength inputs are tokenized twice, to retain both exact full token
    counts and the tokenizer's native truncated sequence (including final SEP).
    """
    if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Expected nonempty text inputs")
    if text_pairs is not None and len(text_pairs) != len(texts):
        raise ValueError("Text pairs must align with the primary inputs")
    features, lengths = {}, []
    for start in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[start:start + batch_size]]
        pairs = None if text_pairs is None else text_pairs[start:start + batch_size]
        tokens = tokenizer(batch, text_pair=pairs, truncation=False, padding=False, verbose=False)
        full_lengths = [len(ids) for ids in tokens["input_ids"]]
        long = [i for i, size in enumerate(full_lengths) if size > max_length]
        if long:
            clipped = tokenizer([batch[i] for i in long],
                                text_pair=None if pairs is None else [pairs[i] for i in long],
                                truncation=True, max_length=max_length, padding=False, verbose=False)
            for key in tokens:
                for local, index in enumerate(long):
                    tokens[key][index] = clipped[key][local]
        for key, values in tokens.items():
            features.setdefault(key, []).extend(values)
        lengths.extend(full_lengths)
    return features, np.asarray(lengths, dtype=np.int64)


def token_statistics(lengths, max_length):
    return {"texts": len(lengths), "tokens_before_truncation": int(lengths.sum()),
            "max_tokens": int(lengths.max()), "median_tokens": float(np.median(lengths)),
            "p95_tokens": float(np.percentile(lengths, 95)),
            "truncated_texts": int((lengths > max_length).sum()),
            "truncated_fraction": float((lengths > max_length).mean()),
            "tokens_removed": int(np.maximum(lengths - max_length, 0).sum())}


def padded_tokens(encoder, features, indices, options, fixed_length=None):
    records = [{key: values[int(i)] for key, values in features.items()} for i in indices]
    tokens = encoder.tokenizer.pad(
        records, padding="max_length" if fixed_length is not None else True,
        max_length=fixed_length, pad_to_multiple_of=options.pad_to_multiple_of,
        return_tensors="pt")
    device = next(encoder.parameters()).device
    return {key: value.pin_memory().to(device, non_blocking=True) if device.type == "cuda"
            else value.to(device) for key, value in tokens.items()}


def measure_candidate(encoder, features, sample, length, batch_size, options):
    """Measure H2D + inference + D2H at a bucket's worst padded length."""
    device = next(encoder.parameters()).device
    indices = np.resize(sample, batch_size)
    # This function owns all CUDA tensors so OOM unwinds them before cleanup.
    for _ in range(options.warmup_steps):
        tokens = padded_tokens(encoder, features, indices, options, length)
        vectors = encoder(tokens).cpu().numpy()
        del tokens, vectors
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(options.probe_steps):
        tokens = padded_tokens(encoder, features, indices, options, length)
        vectors = encoder(tokens).cpu().numpy()
        del tokens, vectors
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    return {"batch_size": batch_size, "padded_length": length, "seconds": seconds,
            "texts_per_second": batch_size * options.probe_steps / seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def select_candidate(records):
    accepted = [record for record in records if record["status"] == "ok"]
    if not accepted:
        raise RuntimeError("No safe batch candidate; lower batch_candidates or free GPU memory")
    return max(accepted, key=lambda record: record["texts_per_second"])["batch_size"]


def tune_bucket(encoder, features, indices, length, options):
    device = next(encoder.parameters()).device
    gc.collect()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    budget = min(total * options.memory_limit_fraction,
                 torch.cuda.memory_allocated(device) + free * options.memory_limit_fraction)
    records = []
    was_training = encoder.training
    encoder.eval()
    try:
        with torch.inference_mode():
            for batch_size in options.batch_candidates:
                try:
                    record = measure_candidate(encoder, features, indices[:batch_size],
                                               length, batch_size, options)
                    record["status"] = ("ok" if record["peak_allocated_bytes"] <= budget
                                        else "memory_limit")
                except torch.cuda.OutOfMemoryError:
                    record = {"batch_size": batch_size, "padded_length": length, "status": "oom"}
                gc.collect()
                torch.cuda.empty_cache()
                records.append(record)
                print(json.dumps({"stage": "batch_probe", **record}), flush=True)
                if record["status"] != "ok":
                    break
    finally:
        encoder.train(was_training)
    return {"batch_size": select_candidate(records), "memory_budget_bytes": int(budget),
            "probes": records}


def encode_prepared(encoder, features, lengths, options, schedule, output, on_profile=None):
    """Write [texts,D] by original indices after stable length sorting.

    schedule is shared across datasets. Only unseen length buckets are profiled.
    The output may be a flattened view of a [queries,5,D] .npy memory map.
    """
    actual = np.minimum(lengths, encoder.settings.max_length)
    if options.length_buckets[-1] != encoder.settings.max_length:
        raise ValueError("Last bucket must equal model max_length")
    if output.shape != (len(lengths), encoder.backbone.config.hidden_size):
        raise ValueError("Incorrect output shape")
    done, batches, padded_count, lower = 0, 0, 0, 0
    started = time.perf_counter()
    was_training = encoder.training
    encoder.eval()
    try:
        with torch.inference_mode():
            for bound in options.length_buckets:
                indices = np.flatnonzero((actual > lower) & (actual <= bound))
                lower = bound
                if not len(indices):
                    continue
                indices = indices[np.argsort(-actual[indices], kind="stable")]
                if str(bound) not in schedule:
                    schedule[str(bound)] = tune_bucket(encoder, features, indices, bound, options)
                    if on_profile:
                        on_profile(schedule)
                profile = schedule[str(bound)]
                offset = 0
                while offset < len(indices):
                    batch_size = profile["batch_size"]
                    selected = indices[offset:offset + batch_size]
                    try:
                        vectors, padded = infer_batch(encoder, features, selected, options)
                    except torch.cuda.OutOfMemoryError:
                        gc.collect()
                        torch.cuda.empty_cache()
                        if len(selected) == 1:
                            raise
                        # Keep completed rows; retry this uncommitted batch at a smaller size.
                        profile["batch_size"] = max(1, len(selected) // 2)
                        profile.setdefault("runtime_oom_reductions", []).append(profile["batch_size"])
                        if on_profile:
                            on_profile(schedule)
                        continue
                    output[selected] = vectors
                    padded_count += padded
                    offset += len(selected)
                    done += len(selected)
                    batches += 1
                    if batches % options.progress_every == 0 or done == len(lengths):
                        elapsed = time.perf_counter() - started
                        print(json.dumps({"stage": "encode", "texts_done": done,
                                          "texts_total": len(lengths), "seconds": elapsed,
                                          "texts_per_second": done / elapsed}), flush=True)
    finally:
        encoder.train(was_training)
    return {**token_statistics(lengths, encoder.settings.max_length),
            "padded_tokens_processed": padded_count,
            "padding_fraction": 1 - float(actual.sum()) / padded_count}


def infer_batch(encoder, features, selected, options):
    tokens = padded_tokens(encoder, features, selected, options)
    vectors = encoder(tokens)
    if vectors.dtype != torch.float32 or not torch.isfinite(vectors).all():
        raise FloatingPointError("Invalid float32 encoder output")
    return vectors.cpu().numpy(), tokens["input_ids"].numel()


def validate_arrays(folder, rows, dataset, dim, normalize):
    name = "products" if dataset == "catalog" else "reviews"
    values = np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    expected = (len(rows), dim) if dataset == "catalog" else (len(rows), 5, dim)
    id_key = "item_id" if dataset == "catalog" else "query_id"
    if values.shape != expected or values.dtype != np.float32:
        raise ValueError("Invalid saved embedding shape or dtype")
    if json.loads((folder / "ids.json").read_text(encoding="utf-8")) != [r[id_key] for r in rows]:
        raise ValueError("Saved embedding IDs differ from source order")
    for start in range(0, len(values), 1024):
        block = values[start:start + 1024]
        if not np.isfinite(block).all():
            raise ValueError("Saved embeddings contain NaN or Inf")
        if normalize and not np.allclose(np.linalg.norm(block, axis=-1), 1, atol=1e-5, rtol=0):
            raise ValueError("Saved embeddings are not unit vectors")
    if dataset != "catalog":
        queries = np.load(folder / "queries.npy", mmap_mode="r", allow_pickle=False)
        if queries.shape != (len(rows), dim) or queries.dtype != np.float32:
            raise ValueError("Invalid derived mean shape or dtype")
        for start in range(0, len(rows), 1024):
            expected_mean = mean_reviews(torch.tensor(values[start:start + 1024]), normalize).numpy()
            if not np.allclose(queries[start:start + 1024], expected_mean, atol=1e-6, rtol=0):
                raise ValueError("Derived means differ from saved review vectors")
    return list(values.shape)


def verify_encoder_run(path):
    """Recheck hashes, current processed provenance, IDs, vectors and auxiliary means."""
    path = Path(path)
    manifest = json.loads((path / "encoder_artifacts.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if manifest["status"] != "verified" or summary["status"] != "complete":
        raise ValueError("Encoder run is incomplete")
    if (manifest["run_id"] != summary["run_id"] or manifest["input_data"] != summary["input_data"]
            or manifest["full"] != (summary["limit_per_dataset"] is None)):
        raise ValueError("Encoder manifest and summary disagree")
    if summary["input_data"] != current_data_identity(verify_files=True):
        raise ValueError("Encoder run does not match current processed data")
    for name, digest in manifest["artifact_sha256"].items():
        if file_sha256(path / name) != digest:
            raise ValueError("Encoder artifact hash mismatch: " + name)
    shapes = {}
    for dataset, info in summary["datasets"].items():
        rows, digest = load_source(dataset)
        if digest != info["source_sha256"]:
            raise ValueError("Encoder source hash mismatch")
        if info["total_source_rows"] != len(rows) or (manifest["full"] and info["encoded_rows"] != len(rows)):
            raise ValueError("Encoder coverage differs from source")
        rows = rows[:info["encoded_rows"]]
        shapes[dataset] = validate_arrays(path / dataset, rows, dataset,
                                          summary["embedding_dim"], summary["config"]["normalize"])
    return {"status": "verified", "full": manifest["full"], "shapes": shapes}


def run_gpu_encoding(config, options, datasets=("catalog", "train_gold", "test_queries"),
                     limit=32, run_id=None):
    if (not datasets or len(set(datasets)) != len(datasets)
            or set(datasets) - {"catalog", "train_gold", "test_queries"}):
        raise ValueError("Choose unique supported datasets")
    if config.query_mode != "per_review":
        raise ValueError("GPU baseline preserves five separate review vectors; use per_review")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive or None")
    if options.length_buckets[-1] != config.max_length:
        raise ValueError("Last bucket must equal model max_length")
    dtype = resolve_precision(config) if options.precision == "auto" else options.precision
    if not torch.cuda.is_available() or not config.device.startswith("cuda"):
        raise RuntimeError("Measured encoder execution requires a CUDA GPU kernel")
    requested = config
    config = replace(config, dtype=dtype)
    run_id = run_id or ("encoder_e5_large_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                        + "_" + uuid.uuid4().hex[:8])
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        raise ValueError("Invalid run_id")
    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)
    seed = load_project_config()["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    info = torch.cuda.get_device_properties(config.device)
    report = {"status": "running", "run_id": run_id, "seed": seed,
              "scope": "encoder inference only; review aggregation method undecided",
              "limit_per_dataset": limit, "config": config.to_dict(), "datasets": {},
              "input_data": current_data_identity(verify_files=True),
              "source_manifest_sha256": file_sha256(PROJECT_ROOT / "data/source_manifest.json"),
              "gpu": {"name": info.name, "total_memory_bytes": info.total_memory},
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
              "auxiliary_queries": "normalized mean for compatibility; not an aggregation selection"}
    write_json(output / "requested_config.json", requested.to_dict())
    write_json(output / "config.json", config.to_dict())
    write_json(output / "gpu_config.json", asdict(options))
    write_json(output / "runtime.json", runtime_info())
    write_json(output / "summary.json", report)
    started, schedule, dataset_peaks = time.perf_counter(), {}, []
    encoder = None
    try:
        # Validate all seven supplied originals before any model download.
        report["verified_original_files"] = verify_originals()
        encoder = TextEncoder.load(config, PROJECT_ROOT / "cache/huggingface")
        report["resolved_model_revision"] = encoder.resolved_revision
        report["embedding_dim"] = dim = encoder.backbone.config.hidden_size
        report["attention_implementation"] = encoder.backbone.config._attn_implementation
        for dataset in datasets:
            tick = time.perf_counter()
            rows, digest = load_source(dataset)
            total_rows = len(rows)
            rows = rows if limit is None else rows[:limit]
            texts = ([product_text(row, config.product_fields) for row in rows] if dataset == "catalog"
                     else query_texts(rows, "per_review"))
            prefix = config.passage_prefix if dataset == "catalog" else config.query_prefix
            print(json.dumps({"stage": "tokenize", "dataset": dataset, "texts": len(texts)}), flush=True)
            features, lengths = prepare_texts(encoder.tokenizer, texts, prefix, config.max_length,
                                              options.tokenize_batch_size)
            del texts
            folder = output / dataset
            folder.mkdir()
            name = "products" if dataset == "catalog" else "reviews"
            shape = (len(rows), dim) if dataset == "catalog" else (len(rows), 5, dim)
            values = np.lib.format.open_memmap(folder / (name + ".npy"), mode="w+",
                                               dtype=np.float32, shape=shape)
            torch.cuda.reset_peak_memory_stats(config.device)
            stats = encode_prepared(encoder, features, lengths, options, schedule,
                                    values.reshape(-1, dim),
                                    lambda s: write_json(output / "batch_profile.json", s))
            values.flush()
            shapes = {name: list(shape)}
            if dataset != "catalog":
                means = np.lib.format.open_memmap(folder / "queries.npy", mode="w+",
                                                 dtype=np.float32, shape=(len(rows), dim))
                for start in range(0, len(rows), 1024):
                    means[start:start + 1024] = mean_reviews(torch.from_numpy(values[start:start + 1024]),
                                                             config.normalize).numpy()
                means.flush()
                shapes["queries"] = [len(rows), dim]
                del means
            write_json(folder / "ids.json", [row["item_id" if dataset == "catalog" else "query_id"]
                                             for row in rows])
            validate_arrays(folder, rows, dataset, dim, config.normalize)
            dataset_peaks.append(torch.cuda.max_memory_allocated(config.device))
            report["datasets"][dataset] = {"source_sha256": digest, "total_source_rows": total_rows,
                "encoded_rows": len(rows), "shapes": shapes, "dtype": "float32", "token_stats": stats,
                "seconds": time.perf_counter() - tick, "cuda_peak_allocated_bytes": dataset_peaks[-1]}
            write_json(output / "summary.json", report)
            print(json.dumps({"dataset": dataset, **report["datasets"][dataset]}), flush=True)
            del rows, features, lengths, values
        report["status"] = "complete"
        report["seconds"] = time.perf_counter() - started
        # Probes reset CUDA counters: report their peaks separately, not as full-run telemetry.
        report["cuda_peak_allocated_bytes"] = max(dataset_peaks + [
            p.get("peak_allocated_bytes", 0) for s in schedule.values() for p in s["probes"]])
    except BaseException as exc:
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        write_json(output / "summary.json", report)
        raise
    finally:
        del encoder
        gc.collect()
        torch.cuda.empty_cache()
    write_json(output / "summary.json", report)
    write_json(output / "encoder_artifacts.json", {
        "status": "verified", "run_id": run_id, "full": limit is None,
        "input_data": report["input_data"],
        "artifact_sha256": {p.relative_to(output).as_posix(): file_sha256(p)
                            for p in output.rglob("*") if p.is_file() and p.name != "encoder_artifacts.json"}})
    return output
