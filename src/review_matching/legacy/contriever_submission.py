"""Generate Kaggle Top-10 CSVs from the frozen and Stage 1 Contriever runs."""

import argparse
import hashlib
import io
import json
import os
from pathlib import PurePosixPath
import tarfile
from types import SimpleNamespace
from time import perf_counter

import numpy as np
import torch

from .bm25 import deterministic_top_k
from .category_hierarchy import PathTaxonomy, seed_runtime
from .contriever_maxsim_data import Tokens, fingerprint
from .contriever_maxsim_model import Retriever, frozen_encoder
from .contriever_maxsim_search import CatalogCache
from .contriever_maxsim_training import log
from .contriever_stage2_mining import fusion_rank, score_catalog
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .dense_submission import write_submission
from .dense_topm import topm_scores
from .encoder_data import file_sha256, query_texts
from .lora_training import run_directory
from .maxsim_experiment import atomic_npz
from .processed_data import ProcessedSource
from .zeroshot_biencoder import encode_catalog, encode_texts, load_encoder


VARIANTS = ("zero_shot", "epoch5", "epoch8", "epoch5_bm25_rrf")


def load_stage1(config):
    path = resolve(config["stage1_archive"])
    if file_sha256(path) != config["stage1_archive_sha256"]:
        raise ValueError("Stage 1 archive differs from the pinned run")
    required = {"config.json", "inputs.json", "summary.json", "catalog_ids.json", "best.pt", "epoch_08.pt"}
    members = {}
    folders = set()
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if member.isfile() and name.name in required:
                if name.name in members:
                    raise ValueError(f"Duplicate Stage 1 archive member: {name.name}")
                members[name.name] = archive.extractfile(member).read()
                folders.add(name.parent)
    if set(members) != required or len(folders) != 1:
        raise ValueError("Expected both trained checkpoints and metadata from one Stage 1 run")
    trained = json.loads(members["summary.json"])
    if (trained["smoke"] or trained["best_epoch"] != 5 or 8 not in trained["completed_epochs"]
            or trained["precision"] != "torch.float32" or trained["selection_metric"] != "recall@200"):
        raise ValueError("Stage 1 archive does not contain the expected FP32 training result")
    checkpoints = {}
    for epoch, member in ((5, "best.pt"), (8, "epoch_08.pt")):
        raw = members[member]
        saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        weights = saved["model"]
        if saved["epoch"] != epoch or not weights or any(not value.isfinite().all() for value in weights.values()):
            raise ValueError(f"Invalid Stage 1 checkpoint: {member}")
        checkpoints[epoch] = (weights, {"member": member, "sha256": hashlib.sha256(raw).hexdigest()})
    return (json.loads(members["config.json"]), json.loads(members["inputs.json"]),
            json.loads(members["catalog_ids.json"]), checkpoints)


def load_contriever_data(stage1, expected, archived_catalog_ids):
    source = ProcessedSource(stage1["data_dir"], stage1["data_manifest_sha256"])
    catalog, catalog_hash = source("catalog")
    train, train_hash = source("train_gold")
    queries, test_hash = source("test_queries")
    catalog_ids = [row["item_id"] for row in catalog]
    query_ids = [row["query_id"] for row in queries]
    if (catalog_hash != expected["catalog_sha256"] or train_hash != expected["queries_sha256"]
            or catalog_ids != archived_catalog_ids):
        raise ValueError("Stage 1 catalog or training taxonomy provenance differs")
    taxonomy = PathTaxonomy([row["category_path"].split(" > ") for row in train])
    hashes = {"catalog_sha256": catalog_hash, "train_gold_sha256": train_hash, "test_queries_sha256": test_hash}
    return SimpleNamespace(catalog=catalog, train=train, queries=queries, catalog_ids=catalog_ids,
                           query_ids=query_ids, taxonomy=taxonomy, hashes=hashes)


def load_inputs(config, stage1, expected, archived_catalog_ids):
    data = load_contriever_data(stage1, expected, archived_catalog_ids)
    catalog_hash, test_hash = data.hashes["catalog_sha256"], data.hashes["test_queries_sha256"]
    catalog_ids, query_ids = data.catalog_ids, data.query_ids
    bm25 = resolve(config["bm25_test_run"])
    summary = read_json(bm25 / "summary.json")
    ranked_file = "test_queries/top_indices.npy"
    files = ("catalog_ids.json", "test_queries/query_ids.json", ranked_file)
    checksums = {name: summary["artifact_sha256"][name] for name in files}
    check_hashes(bm25, checksums)
    if (summary["status"] != "complete" or summary["catalog_source_sha256"] != catalog_hash
            or summary["datasets"]["test_queries"]["source_sha256"] != test_hash
            or summary["config"] != read_json(resolve(config["bm25_config"]))
            or read_json(bm25 / files[0]) != catalog_ids or read_json(bm25 / files[1]) != query_ids):
        raise ValueError("BM25 test candidates do not match catalog and test query order")
    lexical = np.load(bm25 / ranked_file, allow_pickle=False)
    depth = config["fusion"]["bm25_depth"]
    if (lexical.ndim != 2 or lexical.shape[0] != len(query_ids) or lexical.shape[1] < depth
            or lexical.dtype.kind not in "iu" or np.any((lexical < 0) | (lexical >= len(catalog_ids)))
            or np.any(np.diff(np.sort(lexical, axis=1), axis=1) == 0)):
        raise ValueError("Invalid BM25 test rank matrix")
    data.lexical = lexical[:, :depth]
    data.hashes["bm25_test_sha256"] = checksums
    return data


def load_progress(path, identity, count, depth, catalog_size):
    if not path.is_file():
        return np.full((count, depth), -1, dtype=np.int32), 0
    with np.load(path, allow_pickle=False) as saved:
        ranked, done = saved["rows"], int(saved["done"].item())
        if (saved["identity"].item() != identity or ranked.shape != (count, depth)
                or ranked.dtype != np.int32 or not 0 <= done <= count
                or np.any((ranked[:done] < 0) | (ranked[:done] >= catalog_size))
                or np.any(np.diff(np.sort(ranked[:done], axis=1), axis=1) == 0)):
            raise ValueError(f"Ranking progress does not match the run: {path.name}")
    return ranked, done


def rank_scores(scores, depth):
    return np.stack([deterministic_top_k(row, depth) for row in scores])


@torch.inference_mode()
def rank_frozen(config, args, data, device, path, identity, cache_dir, source=None):
    ranked, done = load_progress(path, identity, len(data.queries), 10, len(data.catalog))
    if done == len(ranked):
        return ranked
    reference = read_json(resolve(config["zero_shot_config"]))
    spec = reference["models"]["contriever"]
    encoder = load_encoder(spec, reference, str(device), "float32", args.encode_batch or 16, cache_dir)
    if encoder.resolved_revision != spec["revision"]:
        raise ValueError("Frozen encoder did not load the pinned revision")
    catalog_config, catalog_dir, catalog_identity = config, path.parent, identity
    if source is not None:
        catalog_config = {**config, "zero_shot_catalog_block": source["block"]}
        catalog_dir, catalog_identity = resolve(source["directory"]), source["identity"]
    products = frozen_catalog_vectors(catalog_config, data.catalog, encoder, spec, catalog_dir,
                                      catalog_identity, device, read_only=source is not None)
    if source is not None:
        log("zero_shot_catalog_reused", products=len(products), directory=source["directory"])
    query_block = config["zero_shot_query_block"]
    batch = config["zero_shot_search_batch"]
    for first in range(done, len(ranked), query_block):
        last = min(first + query_block, len(ranked))
        reviews, _ = encode_texts(encoder, query_texts(data.queries[first:last], "per_review"),
                                  prefix=encoder.settings.query_prefix)
        reviews = torch.from_numpy(reviews).to(device).view(last - first, 5, -1)
        for start in range(first, last, batch):
            block = reviews[start - first:start - first + batch]
            scores = (block.flatten(0, 1) @ products.T).view(len(block), 5, len(products))
            ranked[start:start + len(block)] = rank_scores(topm_scores(scores, (2,))["top2"].cpu().numpy(), 10)
        atomic_npz(path, identity=identity, done=last, rows=ranked)
        log("zero_shot_search", done=last, total=len(ranked))
    return ranked


def frozen_catalog_vectors(config, catalog, encoder, spec, output, identity, device, *, read_only=False):
    width = encoder.backbone.config.hidden_size
    products = np.empty((len(catalog), width), dtype=np.float32)
    catalog_block = config["zero_shot_catalog_block"]
    for first in range(0, len(products), catalog_block):
        last = min(first + catalog_block, len(products))
        vectors_path = output / f"zero_shot_catalog_{first:05d}.npz"
        if vectors_path.is_file():
            with np.load(vectors_path, allow_pickle=False) as saved:
                vectors = saved["vectors"]
                if (saved["identity"].item() != identity or vectors.shape != (last - first, width)
                        or vectors.dtype != np.float32 or not np.isfinite(vectors).all()):
                    raise ValueError(f"Invalid saved encoder vectors: {vectors_path.name}")
        else:
            if read_only:
                raise FileNotFoundError(f"Missing source catalog cache: {vectors_path}")
            log("zero_shot_encode_catalog", first=first, last=last, total=len(products))
            vectors, _ = encode_catalog(encoder, catalog[first:last], spec["pair_title"])
            atomic_npz(vectors_path, identity=identity, vectors=vectors)
        products[first:last] = vectors
    return torch.from_numpy(products).to(device)


def aggregation_catalog_source(path, execution):
    receipt = read_json(resolve(path) / "execution.json")
    block = receipt["config"]["zero_shot_catalog_block"]
    if (receipt["smoke"] or execution["smoke"] or "zero_shot" not in receipt["config"]["variants"]
            or not isinstance(block, int) or block < 1
            or receipt["inputs"]["catalog_sha256"] != execution["input_hashes"]["catalog_sha256"]
            or receipt["zero_shot_config_sha256"] != execution["zero_shot_reference_sha256"]
            or receipt["catalog"] != execution["catalog"] or receipt["dtype"] != execution["dtype"]):
        raise ValueError("Source aggregation cache differs from the full frozen catalog configuration")
    return {"directory": path, "block": block, "identity": fingerprint(receipt)}


class LeadingReviews:
    """Score only the first `count` (>= 3) reviews of queries padded to five for encoding."""

    def __init__(self, cache, count):
        if not 3 <= count <= 5:
            raise ValueError("Top-3 review aggregation needs three to five real reviews")
        self.cache, self.count, self.tile = cache, count, cache.tile

    def queries(self, rows):
        return self.cache.queries(rows)

    def score(self, reviews, query_mask, selection):
        return self.cache.score(reviews[:, :self.count], query_mask[:, :self.count], selection)


@torch.inference_mode()
def rank_maxsim(args, data, device, stage1, checkpoint, depth, path, identity, *,
                full_finetuning=False, with_scores=False, profile=None, reviews_used=5):
    ranked, done = load_progress(path, identity, len(data.queries), depth, len(data.catalog))
    if with_scores:
        ranked_scores = np.zeros(ranked.shape, dtype=np.float32)
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                ranked_scores = saved["scores"]
            if (ranked_scores.shape != ranked.shape or ranked_scores.dtype != np.float32
                    or not np.isfinite(ranked_scores[:done]).all()):
                raise ValueError(f"Saved MaxSim scores do not match the run: {path.name}")
    if done == len(ranked):
        return (ranked, ranked_scores) if with_scores else ranked
    started = perf_counter()
    rows = np.arange(len(ranked))
    encoder = frozen_encoder(stage1, device)
    if encoder.resolved_revision != stage1["revision"]:
        raise ValueError("MaxSim encoder did not load the pinned revision")
    tokens = Tokens(encoder.tokenizer, data, stage1, selected=rows)
    model = Retriever(encoder, data.taxonomy, stage1, full_finetuning=full_finetuning).to(device)
    model.restore_trainable(checkpoint)
    model.eval()
    placement = args.catalog_device or ("gpu" if device.type == "cuda" else "cpu")
    log("maxsim_encode_catalog", run=path.stem, products=len(data.catalog), resume_queries=done,
        catalog_device=placement)
    cache = CatalogCache(model, tokens, stage1, device, torch.float32, placement)
    if reviews_used != 5:
        cache = LeadingReviews(cache, reviews_used)
    if profile is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        profile["maxsim_setup_seconds"] = perf_counter() - started
        started = perf_counter()
        profile["maxsim_remaining_queries"] = len(ranked) - done
    settings = stage1["evaluation"]
    last_saved = done
    for start in range(done, len(ranked), settings["query_batch"]):
        stop = min(start + settings["query_batch"], len(ranked))
        scores = score_catalog(cache, rows[start:stop], len(data.catalog))
        ranked[start:stop] = rank_scores(scores, depth)
        if with_scores:
            ranked_scores[start:stop] = np.take_along_axis(scores, ranked[start:stop], axis=1)
        if stop - last_saved >= settings["progress_every"] or stop == len(ranked):
            extra = {"scores": ranked_scores} if with_scores else {}
            atomic_npz(path, identity=identity, done=stop, rows=ranked, **extra)
            log("maxsim_search", run=path.stem, done=stop, total=len(ranked))
            last_saved = stop
    if profile is not None:
        profile["maxsim_search_seconds"] = perf_counter() - started
    return (ranked, ranked_scores) if with_scores else ranked


def run(config, args, data, stage1, checkpoints, device):
    output = run_directory(args.run_id)
    if output.exists() != args.resume:
        raise ValueError("Use a new --run-id for a fresh run or --resume for an existing run")
    execution = {
        "config": config, "zero_shot_reference_sha256": file_sha256(resolve(config["zero_shot_config"])),
        "input_hashes": data.hashes, "variants": args.variants, "smoke": args.smoke, "device": str(device),
        "catalog": len(data.catalog), "test_queries": len(data.queries), "dtype": "float32",
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__), "catalog_device": args.catalog_device, "encode_batch": args.encode_batch,
        "cpu_threads": args.cpu_threads,
    }
    source = None
    if args.zero_shot_catalog_from:
        source = aggregation_catalog_source(args.zero_shot_catalog_from, execution)
        execution["zero_shot_catalog_source"] = source
    if args.resume:
        if read_json(output / "execution.json") != execution:
            raise ValueError("Run input or execution settings differ from the saved run")
    else:
        output.mkdir(parents=True)
        write_json(output / "execution.json", execution)
    identity = fingerprint(execution)
    cache_dir = resolve(args.cache_dir or stage1["cache_dir"])
    stage1["cache_dir"] = str(cache_dir)
    if args.encode_batch:
        stage1["evaluation"]["encode_batch"] = args.encode_batch
    results = {}

    def export(name, ranked, **metadata):
        suffix = "preview" if args.smoke else "submission"
        filename = f"contriever_{name}_{suffix}.csv"
        path = output / filename
        temp = path.with_suffix(".tmp")
        temp.unlink(missing_ok=True)
        verified = write_submission(temp, data.query_ids, data.catalog_ids, ranked[:, :10])
        temp.replace(path)
        results[name] = {"csv": filename, "csv_sha256": file_sha256(path), "validation": verified, **metadata}
        log("csv_verified", variant=name, file=filename, queries=len(ranked), smoke=args.smoke)

    if "zero_shot" in args.variants:
        frozen = rank_frozen(config, args, data, device, output / "zero_shot_ranks.npz", identity, cache_dir, source)
        export("zero_shot", frozen)

    options = config["fusion"]
    for epoch in (5, 8):
        name = f"epoch{epoch}"
        hybrid = epoch == 5 and "epoch5_bm25_rrf" in args.variants
        if not hybrid and name not in args.variants:
            continue
        depth = min(options["dense_depth"], len(data.catalog)) if hybrid else 10
        weights, receipt = checkpoints[epoch]
        dense = rank_maxsim(args, data, device, stage1, weights, depth, output / f"{name}_ranks.npz", identity)
        if name in args.variants:
            export(name, dense, checkpoint=receipt)
        if hybrid:
            fused = np.stack([fusion_rank(d, b[b < len(data.catalog)], options["constant"],
                                          options["bm25_weight"])[:10]
                              for d, b in zip(dense, data.lexical)])
            export("epoch5_bm25_rrf", fused, checkpoint=receipt, fusion=options)
    write_json(output / "summary.json", {**execution, "status": "complete", "outputs": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/contriever_submission.json")
    parser.add_argument("--run-id", default="contriever_20261116_test")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--catalog-device", choices=("cpu", "gpu"))
    parser.add_argument("--encode-batch", type=int)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--cache-dir")
    parser.add_argument("--zero-shot-catalog-from", help="Read frozen catalog vectors from a full aggregation run")
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.cpu_threads < 1 or (args.encode_batch is not None and args.encode_batch < 1):
        parser.error("Batch size and CPU thread count must be positive")
    if len(set(args.variants)) != len(args.variants):
        parser.error("Specify each variant only once")
    if args.zero_shot_catalog_from and (args.smoke or "zero_shot" not in args.variants):
        parser.error("--zero-shot-catalog-from requires full zero-shot inference")
    if device.type not in {"cpu", "cuda"} or (device.type == "cpu" and args.catalog_device == "gpu"):
        parser.error("Use a CPU or CUDA device and a compatible catalog placement")
    if not args.check_data and device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    torch.set_num_threads(args.cpu_threads)
    config = read_json(resolve(args.config))
    stage1, expected, archived_catalog_ids, checkpoints = load_stage1(config)
    data = load_inputs(config, stage1, expected, archived_catalog_ids)
    log("inputs_verified", catalog=len(data.catalog), test_queries=len(data.queries),
        checkpoints={epoch: receipt for epoch, (_, receipt) in checkpoints.items()})
    if args.check_data:
        return
    if args.smoke:
        q, c = config["smoke"]["queries"], config["smoke"]["catalog"]
        data.queries, data.query_ids, data.lexical = data.queries[:q], data.query_ids[:q], data.lexical[:q]
        data.catalog, data.catalog_ids = data.catalog[:c], data.catalog_ids[:c]
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    seed_runtime(stage1["seed"], args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    run(config, args, data, stage1, checkpoints, device)
