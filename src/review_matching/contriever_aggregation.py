"""Choose a Contriever review aggregation on all labeled queries, then export one test CSV."""

import argparse
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from .category_hierarchy import seed_runtime, stratified_split
from .contriever_maxsim_data import Tokens, fingerprint, tokenize
from .contriever_maxsim_model import Retriever, encode_padded, frozen_encoder, score_review_tile
from .contriever_maxsim_training import log
from .contriever_submission import frozen_catalog_vectors, load_contriever_data, load_progress, load_stage1, rank_scores
from .dense import exact_gold_ranks, rank_metrics
from .dense_experiment import read_json, resolve, write_json
from .dense_submission import write_submission
from .dense_topm import topm_scores
from .encoder_data import file_sha256, query_texts
from .lora_training import run_directory
from .maxsim_experiment import atomic_npz
from .zeroshot_biencoder import encode_texts, load_encoder


VARIANTS = ("zero_shot", "epoch5", "epoch8")
METHODS = ("top2", "top3", "max", "mean")


def aggregate(individual, methods):
    """Reduce [B,5,C] independently for each query/product pair."""
    counts = tuple(n for n in (2, 3) if f"top{n}" in methods)
    scores = topm_scores(individual, counts) if counts else {}
    if "max" in methods:
        scores["max"] = individual.amax(dim=1)
    if "mean" in methods:
        scores["mean"] = individual.mean(dim=1)
    return torch.stack([scores[name] for name in methods], dim=1).cpu().numpy()


class FrozenScorer:
    def __init__(self, config, data, settings):
        reference = settings.reference
        spec = reference["models"]["contriever"]
        self.encoder = load_encoder(spec, reference, str(settings.device), "float32",
                                    settings.encode_batch, settings.cache_dir)
        if self.encoder.resolved_revision != spec["revision"]:
            raise ValueError("Frozen encoder did not load the pinned revision")
        self.products = frozen_catalog_vectors(config, data.catalog, self.encoder, spec, settings.output,
                                               settings.identity, settings.device)
        self.device = settings.device
        self.batch = config["zero_shot_search_batch"]

    def scores(self, queries):
        reviews, _ = encode_texts(self.encoder, query_texts(queries, "per_review"),
                                  prefix=self.encoder.settings.query_prefix)
        tensor = torch.from_numpy(reviews).to(self.device).view(len(queries), 5, -1)
        for block in tensor.split(self.batch):
            yield (block.flatten(0, 1) @ self.products.T).view(len(block), 5, len(self.products))


class MaxSimScorer:
    def __init__(self, config, stage1, data, settings, name, weights):
        self.device = settings.device
        self.evaluation = stage1["evaluation"]
        self.query_length = stage1["query_length"]
        self.encode_batch = settings.encode_batch
        encoder = frozen_encoder(stage1, self.device)
        if encoder.resolved_revision != stage1["revision"]:
            raise ValueError("MaxSim encoder did not load the pinned revision")
        self.model = Retriever(encoder, data.taxonomy, stage1).to(self.device).eval()
        self.model.restore_trainable(weights)
        self.tokenizer = encoder.tokenizer
        self.tokens = Tokens(self.tokenizer, data, stage1, selected=())
        self.blocks = []
        order = sorted(range(len(data.catalog)), key=lambda i: len(self.tokens.products[i][0]))
        self.canonical = torch.tensor(np.argsort(order), dtype=torch.long, device=self.device)
        size = config["maxsim_catalog_block"]
        # Keep CPU caches file-backed, so a full token catalog need not fit in physical RAM.
        for first in range(0, len(order), size):
            positions = order[first:first + size]
            rows = [self.tokens.products[i] for i in positions]
            path = settings.output / f"{name}_catalog_{first:05d}.pt"
            if not path.is_file():
                started = time.perf_counter()
                log("maxsim_encode_catalog", model=name, first=first, last=first + len(rows), total=len(order))
                vectors, masks = encode_padded(self.model, self.tokens, rows, stage1["doc_length"],
                                               self.encode_batch, self.device, torch.device("cpu"),
                                               torch.float32, torch.float32)
                temp = path.with_suffix(".tmp")
                torch.save({"identity": settings.identity, "vectors": vectors, "masks": masks}, temp)
                temp.replace(path)
                log("maxsim_catalog_progress", model=name, done=first + len(rows), total=len(order),
                    seconds=round(time.perf_counter() - started, 1))
            saved = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
            vectors, masks = saved["vectors"], saved["masks"]
            width = len(rows[-1][0])
            if (saved["identity"] != settings.identity or vectors.dtype != torch.float32
                    or vectors.shape != (len(rows), width, stage1["projection_dim"])
                    or masks.dtype != torch.bool or masks.shape != vectors.shape[:2]):
                raise ValueError(f"Invalid catalog cache: {path.name}")
            self.blocks.append((vectors, masks))
        self.tokens.products.clear()

    def scores(self, queries):
        rows, _ = tokenize(self.tokenizer, query_texts(queries, "per_review"), self.query_length)
        reviews, masks = encode_padded(self.model, self.tokens, rows, self.query_length, self.encode_batch,
                                       self.device, self.device, torch.float32, torch.float32)
        reviews = reviews.view(len(queries), 5, *reviews.shape[1:])
        masks = masks.view(len(queries), 5, -1)
        batch = self.evaluation["query_batch"]
        tile = self.evaluation["doc_tile"]
        for first in range(0, len(queries), batch):
            last = min(first + batch, len(queries))
            parts = []
            for products, doc_masks in self.blocks:
                for left in range(0, len(products), tile):
                    block = slice(left, left + tile)
                    parts.append(score_review_tile(reviews[first:last], masks[first:last],
                                                   products[block].to(self.device), doc_masks[block].to(self.device)))
            individual = torch.cat(parts).permute(1, 2, 0)
            yield individual.index_select(2, self.canonical)


def load_development(path, identity, methods, count, catalog_size):
    if not path.is_file():
        return np.zeros((len(methods), count), dtype=np.int32), 0
    with np.load(path, allow_pickle=False) as saved:
        ranks, done = saved["ranks"], int(saved["done"].item())
        if (saved["identity"].item() != identity or ranks.shape != (len(methods), count)
                or ranks.dtype != np.int32 or not 0 <= done <= count
                or np.any((ranks[:, :done] < 1) | (ranks[:, :done] > catalog_size))):
            raise ValueError(f"Invalid development progress: {path.name}")
    return ranks, done


@torch.inference_mode()
def evaluate(name, create_scorer, queries, methods, gold, catalog_size, block, settings):
    path = settings.output / f"{name}_development.npz"
    ranks, done = load_development(path, settings.identity, methods, len(queries), catalog_size)
    if done == len(queries):
        return ranks
    scorer = create_scorer(name)
    log("development_search_start", model=name, done=done, total=len(queries))
    for first in range(done, len(queries), block):
        started = time.perf_counter()
        last = min(first + block, len(queries))
        offset = first
        for individual in scorer.scores(queries[first:last]):
            stop = offset + len(individual)
            ranks[:, offset:stop] = exact_gold_ranks(aggregate(individual, methods), gold[offset:stop]).T
            offset = stop
        atomic_npz(path, identity=settings.identity, done=last, ranks=ranks)
        log("development_search", model=name, done=last, total=len(queries),
            seconds=round(time.perf_counter() - started, 1))
    return ranks


@torch.inference_mode()
def generate(winner, create_scorer, data, block, settings, smoke):
    name = winner["model"]
    method = winner["aggregation"]
    path = settings.output / "selected_test_ranks.npz"
    identity = fingerprint([settings.identity, name, method])
    ranked, done = load_progress(path, identity, len(data.queries), 10, len(data.catalog))
    if done < len(data.queries):
        scorer = create_scorer(name)
        log("test_search_start", model=name, aggregation=method, done=done, total=len(ranked))
        for first in range(done, len(ranked), block):
            last = min(first + block, len(ranked))
            offset = first
            for individual in scorer.scores(data.queries[first:last]):
                scores = aggregate(individual, (method,))[:, 0]
                ranked[offset:offset + len(scores)] = rank_scores(scores, 10)
                offset += len(scores)
            atomic_npz(path, identity=identity, done=last, rows=ranked)
            log("test_search", model=name, aggregation=method, done=last, total=len(ranked))
    suffix = "preview" if smoke else "submission"
    csv = settings.output / f"contriever_{name}_{method}_{suffix}.csv"
    temp = csv.with_suffix(".tmp")
    temp.unlink(missing_ok=True)
    verified = write_submission(temp, data.query_ids, data.catalog_ids, ranked)
    temp.replace(csv)
    return {"csv": csv.name, "sha256": file_sha256(csv), "validation": verified}


def run(config, submission, stage1, data, checkpoints, args, device, gold, held_out):
    output = run_directory(args.run_id)
    if output.exists() != args.resume:
        raise ValueError("Use a fresh run ID, or pass --resume for an existing run")
    methods, variants = config["review_aggregations"], config["variants"]
    reference_path = resolve(submission["zero_shot_config"])
    execution = {
        "config": config, "submission_config": submission, "inputs": data.hashes, "smoke": args.smoke,
        "catalog": len(data.catalog), "development": len(data.train), "test_queries": len(data.queries),
        "archive_config": stage1, "zero_shot_config_sha256": file_sha256(reference_path),
        "checkpoints": {str(epoch): receipt for epoch, (_, receipt) in checkpoints.items()},
        "device": str(device), "torch": str(torch.__version__), "dtype": "float32",
        "cpu_threads": args.cpu_threads, "encode_batch": args.encode_batch,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    if args.resume:
        if read_json(output / "execution.json") != execution:
            raise ValueError("Run settings or input hashes changed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "execution.json", execution)
    identity = fingerprint(execution)
    cache_dir = str(resolve(args.cache_dir or stage1["cache_dir"]))
    stage1 = {**stage1, "cache_dir": cache_dir}
    settings = SimpleNamespace(device=device, output=output, identity=identity, cache_dir=cache_dir,
                               encode_batch=args.encode_batch, reference=read_json(reference_path))

    def create_scorer(name):
        if name == "zero_shot":
            frozen_config = {**submission, "zero_shot_catalog_block": config["zero_shot_catalog_block"]}
            return FrozenScorer(frozen_config, data, settings)
        weights, _ = checkpoints[int(name.removeprefix("epoch"))]
        return MaxSimScorer(config, stage1, data, settings, name, weights)

    results = []
    blocks = {"zero_shot": submission["zero_shot_query_block"],
              "epoch5": config["maxsim_query_block"], "epoch8": config["maxsim_query_block"]}
    for name in variants:
        ranks = evaluate(name, create_scorer, data.train, methods, gold, len(data.catalog), blocks[name], settings)
        for method, values in zip(methods, ranks):
            results.append({"model": name, "aggregation": method,
                            "all_labeled": rank_metrics(values, len(data.catalog)),
                            "stage1_validation": rank_metrics(values[held_out], len(data.catalog))})
        # Keep completed variants visible while the next CPU stage is running.
        write_json(output / "development_metrics.json", results)
        log("development_complete", model=name, queries=len(gold))
    winner = max(results, key=lambda row: (row["all_labeled"]["hits@10"], row["all_labeled"]["mrr@10"]))
    write_json(output / "selection.json", winner)
    log("selected", model=winner["model"], aggregation=winner["aggregation"], metrics=winner["all_labeled"])
    result = generate(winner, create_scorer, data, blocks[winner["model"]], settings, args.smoke)
    write_json(output / "summary.json", {**execution, "status": "complete", "selection": winner, "output": result})
    log("csv_verified", **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/contriever_aggregation.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--encode-batch", type=int, default=16)
    parser.add_argument("--cache-dir")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if min(args.encode_batch, args.cpu_threads) < 1 or device.type not in {"cpu", "cuda"}:
        parser.error("Expected a CPU or CUDA device and positive batch/thread counts")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    config = read_json(resolve(args.config))
    for name, choices in (("variants", VARIANTS), ("review_aggregations", METHODS)):
        values = config[name]
        if not values or len(set(values)) != len(values) or not set(values) <= set(choices):
            parser.error(f"Invalid {name}")
    if min(config["zero_shot_catalog_block"], config["maxsim_catalog_block"], config["maxsim_query_block"]) < 1:
        parser.error("Catalog and query blocks must be positive")

    torch.set_num_threads(args.cpu_threads)
    submission = read_json(resolve(config["submission_config"]))
    stage1, expected, catalog_ids, checkpoints = load_stage1(submission)
    data = load_contriever_data(stage1, expected, catalog_ids)
    paths = [row["category_path"] for row in data.train]
    split = stratified_split(data.taxonomy.leaf_ids(paths), stage1["validation_count"], stage1["seed"])
    if fingerprint(split) != expected["split_sha256"]:
        raise ValueError("Stage 1 validation split differs from the trained checkpoint")
    item_rows = {item_id: i for i, item_id in enumerate(data.catalog_ids)}
    gold = np.asarray([item_rows[row["item_id"]] for row in data.train], dtype=np.int32)
    held_out = np.isin(np.arange(len(gold)), split["valid"])
    if args.smoke:
        count = submission["smoke"]["queries"]
        width = submission["smoke"]["catalog"]
        dev_rows = np.sort(np.r_[np.flatnonzero(held_out)[:count // 2],
                                np.flatnonzero(~held_out)[:count - count // 2]])
        keep = np.union1d(np.arange(width), gold[dev_rows])
        data.catalog = [data.catalog[i] for i in keep]
        data.catalog_ids = [data.catalog_ids[i] for i in keep]
        data.train = [data.train[i] for i in dev_rows]
        data.queries, data.query_ids = data.queries[:count], data.query_ids[:count]
        gold, held_out = np.searchsorted(keep, gold[dev_rows]), held_out[dev_rows]
    log("inputs_verified", catalog=len(data.catalog), development=len(gold),
        stage1_validation=int(held_out.sum()), test_queries=len(data.queries), device=str(device))
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    seed_runtime(stage1["seed"], args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    run(config, submission, stage1, data, checkpoints, args, device, gold, held_out)
