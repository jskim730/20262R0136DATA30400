"""Load the archived Stage 1 checkpoints and rank the full catalog with MaxSim."""

import hashlib
import io
import json
from pathlib import PurePosixPath
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import tarfile
import torch

from ..common.io import atomic_npz, file_sha256, resolve
from ..common.runs import log
from ..data.processed import ProcessedSource
from ..data.split import PathTaxonomy
from .bm25 import deterministic_top_k
from .stage1_data import Tokens
from .stage1_model import frozen_encoder, Retriever
from .stage1_search import CatalogCache
from .stage2_mining import score_catalog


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
