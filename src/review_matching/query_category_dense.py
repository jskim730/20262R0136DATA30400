"""Frozen dense query-category ablations; all inference stays in the user's runtime."""

from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path, PurePosixPath
import random
import time

import numpy as np
import torch

from .dense import paired_comparison
from .encoding import EncoderConfig, TextEncoder, unit_vectors
from .lora_model import CategoryTree, ConditionalCategoryHead


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def save_array(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    temp.replace(path)


def check_vectors(values, shape=None):
    if (values.dtype != np.float32 or (shape is not None and values.shape != shape)
            or not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values, axis=-1), 1, rtol=0, atol=1e-5)):
        raise ValueError("Expected finite unit float32 vectors with the recorded shape")


class DenseCategoryInputs:
    def __init__(self, root):
        self.root = Path(root).resolve()
        manifest = read_json(self.root / "input_manifest.json")
        if manifest["schema_version"] != "dense-query-category-v1":
            raise ValueError("Unsupported dense query-category bundle")
        for name, expected in manifest["sha256"].items():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or sha256(self.root / name) != expected:
                raise ValueError("Bundle path/hash mismatch: " + name)
        self.identity = sha256(self.root / "input_manifest.json")
        self.queries = read_json(self.root / "input/queries.json")
        self.catalog_ids = read_json(self.root / "input/catalog_ids.json")
        self.tree = CategoryTree(read_json(self.root / "input/taxonomy.json")["paths"])
        self.encoder_config = read_json(self.root / "input/encoder_config.json")
        self.head_config = read_json(self.root / "input/head_config.json")
        self.split = {k: np.asarray(v, dtype=np.int64) for k, v in read_json(self.root / "input/splits.json").items()}
        with np.load(self.root / "input/targets.npz", allow_pickle=False) as archive:
            self.gold = archive["gold"].copy()
            self.labels = archive["labels"].copy()
            self.source_rows = archive["source_rows"].copy()
        self.products = np.load(self.root / "input/products.npy", mmap_mode="r", allow_pickle=False)
        self.cached_reviews = np.load(self.root / "input/cached_reviews.npy", mmap_mode="r", allow_pickle=False)
        self.reference_ranks = np.load(self.root / "input/reference_ranks.npy", allow_pickle=False)
        n, c, width = len(self.queries), len(self.catalog_ids), self.products.shape[-1]
        if (n != manifest["query_count"] or c != manifest["catalog_count"]
                or len({q["query_id"] for q in self.queries}) != n or len(set(self.catalog_ids)) != c
                or any(set(q) != {"query_id", "reviews"} or len(q["reviews"]) != 5
                       or any(not isinstance(r, str) or not r.strip() for r in q["reviews"]) for q in self.queries)
                or self.gold.shape != (n,) or self.labels.shape != (n, 4) or self.source_rows.shape != (n,)
                or self.reference_ranks.shape != (n,) or np.any(self.reference_ranks < 1)
                or np.any((self.gold < 0) | (self.gold >= c)) or len(np.unique(self.source_rows)) != n
                or set(self.split) != {"calibration", "evaluation"}
                or {k: len(v) for k, v in self.split.items()} != manifest["split_sizes"]):
            raise ValueError("Invalid query/catalog/target/split contract")
        np.testing.assert_array_equal(np.sort(np.concatenate(list(self.split.values()))), np.arange(n))
        np.testing.assert_array_equal(self.tree.labels([self.tree.paths[i] for i in self.labels[:, -1]]).numpy(), self.labels)
        check_vectors(self.products, (c, width))
        check_vectors(self.cached_reviews, (n, 5, width))


def validate_config(config):
    for key in ("encode_batch", "query_chunk", "ranking_batch", "cpu_threads", "bootstrap_samples", "smoke_queries_per_split", "max_length"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (not config["depths"] or len(set(config["depths"])) != len(config["depths"])
            or not set(config["depths"]) <= {1, 2, 3, 4}
            or not config["mix_weights"] or any(not 0 < a < 1 for a in config["mix_weights"])
            or not config["confidence_thresholds"] or any(not 0 <= t <= 1 for t in config["confidence_thresholds"])
            or not -1 <= config["minimum_cached_review_cosine"] <= 1
            or config["precision"] not in {"auto", "float32", "float16", "bfloat16"}
            or "{path}" not in config["category_template"]
            or "{path}" not in config["review_template"] or "{review}" not in config["review_template"]):
        raise ValueError("Invalid dense category ablation settings")


def resolve_dtype(device, requested):
    if device.type == "cpu":
        if requested not in {"auto", "float32"}:
            raise ValueError("CPU inference requires float32")
        return torch.float32
    if not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime")
    native = torch.cuda.is_bf16_supported(including_emulation=False)
    requested = ("bfloat16" if native else "float16") if requested == "auto" else requested
    if requested == "bfloat16" and not native:
        raise ValueError("This GPU has no native BF16; use float16/float32")
    return getattr(torch, requested)


def load_encoder(data, config, device, cache_dir):
    from peft import PeftModel
    settings = replace(EncoderConfig(**data.encoder_config), device=str(device), dtype="float32",
                       max_length=config["max_length"], batch_size=config["encode_batch"])
    encoder = TextEncoder.load(settings, cache_dir)
    encoder.backbone = PeftModel.from_pretrained(encoder.backbone, data.root / "input/adapter", is_trainable=False)
    encoder.eval()
    if any(p.requires_grad for p in encoder.parameters()):
        raise RuntimeError("Dense ablation must freeze the encoder and adapter")
    return encoder.to(device)


@torch.inference_mode()
def encode_texts(encoder, texts, batch_size, dtype):
    device = next(encoder.parameters()).device
    vectors, lengths = [], []
    for start in range(0, len(texts), batch_size):
        batch = [encoder.settings.query_prefix + s for s in texts[start:start + batch_size]]
        full = encoder.tokenizer(batch, padding=False, truncation=False, verbose=False)
        lengths.extend(map(len, full["input_ids"]))
        tokens = encoder.tokenizer(batch, padding=True, truncation=True,
                                   max_length=encoder.settings.max_length, return_tensors="pt")
        tokens = {k: v.to(device) for k, v in tokens.items()}
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32):
            result = encoder(tokens)
        vectors.append(result.float().cpu().numpy())
    values = np.concatenate(vectors)
    check_vectors(values)
    stats = {"texts": len(texts), "tokens_before_truncation": int(sum(lengths)),
             "truncated_texts": sum(n > encoder.settings.max_length for n in lengths),
             "tokens_removed": sum(max(0, n - encoder.settings.max_length) for n in lengths),
             "max_tokens": max(lengths)}
    return values, stats


def encode_condition(encoder, data, rows, config, dtype, output, name, paths, identity):
    """Resume after a committed chunk; partial files are never used for retrieval."""
    folder = output / "embeddings"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.npy"
    receipt_path = folder / f"{name}.json"
    condition_identity = digest({"run": identity, "name": name, "paths": paths})
    shape = (len(rows), 5, data.products.shape[-1])
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt["identity"] != condition_identity or sha256(path) != receipt["sha256"]:
            raise ValueError("Completed embedding cache identity/hash mismatch")
        values = np.load(path, allow_pickle=False)
        check_vectors(values, shape)
        print(f"Reused completed query encoding: {name}", flush=True)
        return values
    partial, progress = folder / f"{name}.partial.npy", folder / f"{name}.progress.json"
    if progress.exists():
        state = read_json(progress)
        if state["identity"] != condition_identity:
            raise ValueError("Partial encoding settings changed")
        # Recover a stop between the final array rename and receipt creation.
        if not partial.exists() and path.exists() and state["completed_queries"] == len(rows):
            values = np.load(path, allow_pickle=False)
            check_vectors(values, shape)
            write_json(receipt_path, {**state, "sha256": sha256(path)})
            progress.unlink()
            return values
        target = np.lib.format.open_memmap(partial, mode="r+")
        if target.shape != shape:
            raise ValueError("Partial encoding shape changed")
    else:
        target = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=shape)
        state = {"identity": condition_identity, "completed_queries": 0, "texts": 0,
                 "tokens_before_truncation": 0, "truncated_texts": 0, "tokens_removed": 0, "max_tokens": 0}
        target.flush()
        write_json(progress, state)
    for start in range(state["completed_queries"], len(rows), config["query_chunk"]):
        chosen = rows[start:start + config["query_chunk"]]
        texts = []
        for offset, row in enumerate(chosen):
            for review in data.queries[int(row)]["reviews"]:
                texts.append(review if paths is None else config["review_template"].format(path=paths[start + offset], review=review))
        values, stats = encode_texts(encoder, texts, config["encode_batch"], dtype)
        target[start:start + len(chosen)] = values.reshape(len(chosen), 5, -1)
        target.flush()
        state["completed_queries"] = start + len(chosen)
        for key in ("texts", "tokens_before_truncation", "truncated_texts", "tokens_removed"):
            state[key] += stats[key]
        state["max_tokens"] = max(state["max_tokens"], stats["max_tokens"])
        write_json(progress, state)
        print(f"Encoding {name}: {state['completed_queries']}/{len(rows)} queries", flush=True)
    del target
    partial.replace(path)
    values = np.load(path, allow_pickle=False)
    check_vectors(values, shape)
    write_json(receipt_path, {**state, "sha256": sha256(path)})
    progress.unlink()
    return values


@torch.inference_mode()
def category_predictions(data, reviews, batch_size):
    settings = data.head_config
    head = ConditionalCategoryHead(reviews.shape[-1], data.tree, settings["hidden_dim"], settings["dropout"], settings["level_weights"])
    head.load_state_dict(torch.load(data.root / "input/category_head.pt", map_location="cpu", weights_only=True), strict=True)
    head.eval()
    predicted, confidence = [], []
    for start in range(0, len(reviews), batch_size):
        hidden = head.trunk(torch.from_numpy(reviews[start:start + batch_size]).mean(1))
        parent = torch.ones((len(hidden), 1))
        nodes, scores = [], []
        for depth, layer in enumerate(head.outputs):
            logits = layer(hidden)
            current = torch.empty_like(logits)
            for i, children in enumerate(data.tree.masks[depth]):
                current[:, children] = parent[:, i:i + 1] * logits[:, children].softmax(1)
            torch.testing.assert_close(current.sum(1), torch.ones(len(hidden)), rtol=1e-5, atol=1e-5)
            value, node = current.max(1)
            nodes.append(node.numpy())
            scores.append(value.numpy())
            parent = current
        predicted.append(np.stack(nodes, axis=1))
        confidence.append(np.stack(scores, axis=1))
    return np.concatenate(predicted), np.concatenate(confidence)


def mix_reviews(reviews, categories, weight):
    # [B,5,D] + [B,1,D]; keep candidate-dependent Top-3 aggregation unchanged.
    if reviews.ndim != 3 or reviews.shape[1] != 5 or categories.shape != (len(reviews), reviews.shape[-1]) or not 0 <= weight <= 1:
        raise ValueError("Invalid review/category mixture shapes or weight")
    if weight == 0:
        return reviews.copy()
    mixed = torch.from_numpy(reviews) * (1 - weight) + weight * torch.from_numpy(categories)[:, None, :]
    return unit_vectors(mixed).numpy()


@torch.inference_mode()
def top3_ranks(products, reviews, gold, batch_size):
    if reviews.shape != (len(gold), 5, products.shape[1]):
        raise ValueError("Expected aligned [B,5,D] review embeddings")
    ranks = np.empty(len(gold), dtype=np.int32)
    earlier = torch.arange(len(products), device=products.device)
    for start in range(0, len(gold), batch_size):
        batch = torch.from_numpy(np.array(reviews[start:start + batch_size])).to(products.device)
        scores = (batch @ products.T).topk(3, dim=1).values.mean(1)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite dense scores")
        target = torch.as_tensor(gold[start:start + len(batch)], device=products.device, dtype=torch.long)
        truth = scores.gather(1, target[:, None])
        values = 1 + (scores > truth).sum(1) + ((scores == truth) & (earlier[None, :] < target[:, None])).sum(1)
        ranks[start:start + len(batch)] = values.cpu().numpy()
    return ranks


def metrics(ranks):
    ranks = np.asarray(ranks)
    return {"queries": len(ranks), **{f"recall@{k}": float(np.mean(ranks <= k)) for k in (1, 10, 100, 200)},
            "hits@10": int(np.sum(ranks <= 10)), "mrr@10": float(np.where(ranks <= 10, 1. / ranks, 0).mean())}


def choose_method(ranks, names, calibration):
    return max(names, key=lambda n: (np.mean(ranks[n][calibration] <= 10),
               np.where(ranks[n][calibration] <= 10, 1. / ranks[n][calibration], 0).mean(), n == "baseline", n))


def run_dense_category(data, config, output, cache_dir, device_name="cuda", smoke=False, resume=False):
    validate_config(config)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(device_name)
    dtype = resolve_dtype(device, config["precision"])
    versions = {name: version(name) for name in ("torch", "transformers", "peft", "numpy", "tokenizers")}
    identity = digest({"bundle": data.identity, "config": config, "device": device.type, "dtype": str(dtype),
                       "versions": versions, "smoke": smoke, "code": sha256(__file__)})
    output = Path(output)
    if output.exists():
        if not resume:
            raise FileExistsError(f"Run exists: {output}; use a new run ID or resume")
        if read_json(output / "run.json")["identity"] != identity:
            raise ValueError("Resume data/code/settings/precision/environment changed")
        if (output / "summary.json").is_file():
            return read_json(output / "summary.json")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "run.json", {"identity": identity, "config": config, "dtype": str(dtype), "versions": versions,
                                         "bundle_sha256": data.identity, "smoke": smoke})
    split = {k: v[:config["smoke_queries_per_split"]] if smoke else v for k, v in data.split.items()}
    rows = np.concatenate([split["calibration"], split["evaluation"]])
    ncal = len(split["calibration"])
    portions = {"calibration": np.arange(ncal), "evaluation": np.arange(ncal, len(rows))}
    started = time.perf_counter()
    encoder = load_encoder(data, config, device, cache_dir)
    products = torch.from_numpy(np.array(data.products)).to(device)
    gold = data.gold[rows]
    ranks, specifications = {}, {}

    def rank_variant(name, values, spec):
        folder = output / "ranks"
        folder.mkdir(exist_ok=True)
        path, meta = folder / f"{name}.npy", folder / f"{name}.json"
        if meta.exists():
            saved = read_json(meta)
            if saved["identity"] != identity or sha256(path) != saved["sha256"]:
                raise ValueError("Rank cache identity/hash mismatch")
            result = np.load(path, allow_pickle=False)
        else:
            result = top3_ranks(products, values, gold, config["ranking_batch"])
            save_array(path, result)
            write_json(meta, {"identity": identity, "sha256": sha256(path), "specification": spec})
        ranks[name], specifications[name] = result, spec
        print(f"Ranked {name}: {len(result)} queries against {len(products):,} products", flush=True)

    base = encode_condition(encoder, data, rows, config, dtype, output, "baseline", None, identity)
    cached = np.array(data.cached_reviews[rows])
    cosine = np.sum(base * cached, axis=-1)
    drift = {"mean_review_cosine": float(cosine.mean()), "minimum_review_cosine": float(cosine.min()),
             "maximum_absolute_vector_error": float(np.abs(base - cached).max())}
    if drift["minimum_review_cosine"] < config["minimum_cached_review_cosine"]:
        raise ValueError("Fresh baseline differs too much from the original cached reviews; inspect adapter/input/dtype")
    rank_variant("baseline", base, {"source": "baseline", "mode": "original_reviews"})
    drift["fresh_rank_changed_queries"] = int(np.sum(ranks["baseline"] != data.reference_ranks[rows]))
    drift["cached_evaluation"] = metrics(data.reference_ranks[rows][portions["evaluation"]])
    predicted, confidence = category_predictions(data, base, config["query_chunk"])
    truth = data.labels[rows]
    np.savez_compressed(output / "query_categories.npz", source_rows=data.source_rows[rows], truth=truth,
                        predicted=predicted, confidence=confidence)
    category_vectors = {}
    for depth in config["depths"]:
        path = output / f"category_vectors_d{depth}.npy"
        meta = path.with_suffix(".json")
        if meta.exists():
            saved = read_json(meta)
            if saved["identity"] != identity or sha256(path) != saved["sha256"]:
                raise ValueError("Category vector cache mismatch")
            vectors = np.load(path, allow_pickle=False)
        else:
            texts = [config["category_template"].format(path=" > ".join(p)) for p in data.tree.levels[depth - 1]]
            vectors, stats = encode_texts(encoder, texts, config["encode_batch"], dtype)
            save_array(path, vectors)
            write_json(meta, {"identity": identity, "sha256": sha256(path), "token_statistics": stats})
        check_vectors(vectors, (len(data.tree.levels[depth - 1]), base.shape[-1]))
        category_vectors[depth] = vectors
    for source, nodes in (("oracle", truth), ("predicted", predicted)):
        for depth in config["depths"]:
            ids = nodes[:, depth - 1]
            paths = [" > ".join(data.tree.levels[depth - 1][i]) for i in ids]
            text_name = f"{source}_text_d{depth}"
            values = encode_condition(encoder, data, rows, config, dtype, output, text_name, paths, identity)
            rank_variant(text_name, values, {"source": source, "mode": "text", "depth": depth})
            del values
            for weight in config["mix_weights"]:
                name = f"{source}_mix_d{depth}_w{weight:g}"
                mixed = mix_reviews(base, category_vectors[depth][ids], weight)
                rank_variant(name, mixed, {"source": source, "mode": "mix", "depth": depth, "weight": weight})
                del mixed
    if config["shuffle_control"]:
        nodes = truth[np.random.default_rng(config["seed"]).permutation(len(truth)), -1]
        paths = [" > ".join(data.tree.paths[i]) for i in nodes]
        values = encode_condition(encoder, data, rows, config, dtype, output, "shuffled_text_d4", paths, identity)
        rank_variant("shuffled_text_d4", values, {"source": "shuffled", "mode": "text", "depth": 4})
        del values
    for name, spec in list(specifications.items()):
        if spec["source"] == "predicted":
            for threshold in config["confidence_thresholds"]:
                if threshold == 0:
                    continue
                gated = f"{name}_gate{threshold:g}"
                ranks[gated] = np.where(confidence[:, spec["depth"] - 1] >= threshold, ranks[name], ranks["baseline"])
                specifications[gated] = {**spec, "confidence_threshold": threshold}
    selected = {source: choose_method(ranks, ["baseline"] + [n for n, s in specifications.items() if s["source"] == source],
                                      portions["calibration"]) for source in ("oracle", "predicted")}
    measured = {portion: {name: metrics(values[ids]) for name, values in ranks.items()} for portion, ids in portions.items()}
    result = {"status": "complete", "identity": identity, "smoke": smoke, "config": config, "bundle_sha256": data.identity,
              "precision": str(dtype), "versions": versions,
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "selected_on_calibration": selected, "specifications": specifications, "metrics": measured,
              "selected_evaluation": {source: {"method": name, "metrics": measured["evaluation"][name],
                   "paired_vs_baseline": paired_comparison(ranks[name][portions["evaluation"]], ranks["baseline"][portions["evaluation"]],
                                                            config["seed"], config["bootstrap_samples"])} for source, name in selected.items()},
              "query_category_accuracy": {name: (predicted[ids] == truth[ids]).mean(0).tolist() for name, ids in portions.items()},
              "cached_baseline_drift": drift, "split_sizes": {k: len(v) for k, v in portions.items()},
              "seconds_this_invocation": time.perf_counter() - started,
              "scope": "Inference-only Top-3 over the fixed full catalog; original query re-encoded in the same precision. Oracle query categories are unavailable at deployment. Calibration selects methods; evaluation is reused development data, not a pristine final holdout."}
    np.savez_compressed(output / "all_ranks.npz", **ranks, source_rows=data.source_rows[rows], gold=gold, calibration_count=np.asarray(ncal))
    write_json(output / "summary.json", result)
    return result
