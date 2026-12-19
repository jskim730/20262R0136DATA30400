"""Rank fusion, mining and fixed-size negative groups for Contriever Stage 2."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .bm25 import BM25Config, BM25Index, deterministic_top_k
from .contriever_maxsim_data import fingerprint
from .contriever_maxsim_model import select_by_score
from .contriever_maxsim_search import CatalogCache, metrics
from .dense import rank_batch
from .dense_experiment import read_json, resolve
from .maxsim_experiment import atomic_npz


QUOTAS = {
    # Dense, hybrid, same path, lexical, boundary, random.
    31: (8, 8, 6, 4, 4, 1),
    23: (6, 6, 4, 3, 3, 1),
    15: (4, 4, 3, 2, 1, 1),
}


def fusion_rank(dense, lexical, constant, bm25_weight):
    """Weighted reciprocal rank fusion of unique catalog rows, with stable ties."""
    rows = np.union1d(dense, lexical)
    scores = np.zeros(len(rows), dtype=np.float64)
    for ranking, weight in ((dense, 1 - bm25_weight), (lexical, bm25_weight)):
        scores[np.searchsorted(rows, ranking)] += weight / (constant + np.arange(1, len(ranking) + 1))
    return rows[np.lexsort((rows, -scores))]


def sample_stage2(data, train_row, epoch, config, dense, hybrid, same_path, bm25):
    options = config["stage2"]
    dense_count, hybrid_count, same_count, lexical_count, boundary_count, random_count = QUOTAS[options["negative_count"]]
    query = int(data.train[train_row])
    rng = np.random.default_rng([config["training_seed"], epoch, query])
    selected = [int(data.gold[query])]
    fallbacks = 0
    dense, hybrid, same_path, bm25 = [data.eligible(pool, query) for pool in (dense, hybrid, same_path, bm25)]
    k = options["boundary_rank"]
    hard_depth = options["hard_depth"]
    dense_cut = options["dense_hard_cutoff"]

    def add(count, primary, *backups):
        nonlocal fallbacks
        for attempt, pool in enumerate((primary, *backups)):
            unused = pool[~np.isin(pool, selected)]
            size = min(count, len(unused))
            if size:
                chosen = unused[:size] if attempt else rng.choice(unused, size, replace=False)
                selected.extend(chosen.tolist())
                fallbacks += size if attempt else 0
                count -= size
            if count == 0:
                return
        raise ValueError(f"Insufficient negatives for train query row {query}")

    add(same_count, same_path[:options["same_path_depth"]], same_path)
    add(lexical_count, bm25[:hard_depth], bm25)
    add(dense_count // 2, dense[:dense_cut], dense[:hard_depth], dense)
    add(dense_count - dense_count // 2, dense[dense_cut:hard_depth], dense[:hard_depth], dense)
    inside = np.isin(hybrid, dense[:k])
    rank_positions = np.arange(len(hybrid))
    # Reserve the pool unique to the hybrid first, including farther RRF ranks if necessary.
    for group in (~inside, inside):
        add(hybrid_count // 2, hybrid[group & (rank_positions < hard_depth)], hybrid[group], hybrid)
    boundary = np.union1d(dense[hard_depth:k], hybrid[hard_depth:k])
    beyond = np.union1d(dense[k:options["source_depth"]], hybrid[k:options["source_depth"]])
    add((boundary_count + 1) // 2, boundary, beyond, dense, hybrid)
    if boundary_count // 2:
        add(boundary_count // 2, beyond, boundary, dense, hybrid)
    target = len(selected) + random_count
    if len(data.random) < target:
        raise ValueError(f"Insufficient eligible catalog items for train query row {query}")
    while len(selected) < target:
        candidate = int(rng.choice(data.random))
        if candidate not in selected:
            selected.append(candidate)
    return selected, fallbacks


def bm25_candidates(data, config, smoke, log):
    """Cache depth-500 lexical ranks across rounds. Rank train on the eligible catalog."""
    options = config["stage2"]
    policy = read_json(resolve(config["bm25_run"]) / "summary.json")["config"]
    depth = options["source_depth"]
    rows = np.concatenate((data.train, data.valid))
    identity = fingerprint({"version": 1, "data": data.identity, "catalog_ids": data.catalog_ids,
                            "queries": rows.tolist(), "smoke": smoke, "depth": depth, "policy": policy})
    path = resolve(options["bm25_cache_dir"]) / f"{identity}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["identity"].item() != identity or not np.array_equal(saved["query_rows"], rows):
                raise ValueError("BM25 Top-K cache identity differs")
            ranks = saved["ranks"]
        log("bm25_cache_hit", queries=len(rows), depth=depth, path=str(path))
    else:
        log("bm25_index", products=len(data.catalog), queries=len(rows), depth=depth)
        index = BM25Index(data.catalog, BM25Config(**policy))
        ranks = np.full((len(rows), min(depth, len(data.catalog))), -1, dtype=np.int32)
        all_items = np.arange(len(data.catalog))
        for i, query in enumerate(rows):
            reviews = [review["text"] for review in data.queries[query]["reviews"]]
            scores, _ = index.score(index.config.review_separator.join(reviews), reviews)
            eligible = data.eligible(data.random, query) if i < len(data.train) else all_items
            take = min(depth, len(eligible))
            ranks[i, :take] = eligible[deterministic_top_k(scores[eligible], take)]
            if (i + 1) % options["progress_every"] == 0 or i + 1 == len(rows):
                log("bm25_progress", done=i + 1, total=len(rows))
        path.parent.mkdir(parents=True, exist_ok=True)
        # Distinct temp paths let independent runs build the same cache concurrently.
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                np.savez(handle, identity=identity, query_rows=rows, ranks=ranks)
            except BaseException:
                handle.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    expected = (len(rows), min(depth, len(data.catalog)))
    if ranks.shape != expected or ranks.dtype != np.int32 or np.any((ranks < -1) | (ranks >= len(data.catalog))):
        raise ValueError("Invalid BM25 Top-K cache")
    return ranks[:len(data.train)], ranks[len(data.train):], identity


def score_catalog(cache, rows, size):
    reviews, masks = cache.queries(rows)
    return torch.cat([cache.score(reviews, masks, slice(i, i + cache.tile))
                      for i in range(0, size, cache.tile)], dim=1).cpu().numpy()


@torch.inference_mode()
def search_stage2(model, tokens, data, config, device, dtype, catalog_device, bm25, path, identity, log,
                  *, mining=False):
    """Persist deterministic Top-K ranks and resumable progress, without storing the score matrix."""
    rows = data.train if mining else data.valid
    options = config["stage2"]
    evaluation = config["evaluation"]
    size = len(data.catalog)
    depth = min(options["source_depth"] if mining else evaluation["save_k"], size)
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["identity"].item() != identity or not np.array_equal(saved["query_rows"], rows):
                raise ValueError(f"Stage 2 search provenance differs: {path.name}")
            done = int(saved["done"])
            result = {key: saved[key] for key in saved.files if key not in {"identity", "query_rows", "done"}}
        if not 0 <= done <= len(rows):
            raise ValueError(f"Invalid Stage 2 progress: {path.name}")
        if done == len(rows):
            return result
    else:
        done = 0
        result = {"top_rows": np.full((len(rows), depth), -1, dtype=np.int32),
                  "hybrid_rows": np.full((len(rows), min(depth + bm25.shape[1], size)), -1, dtype=np.int32)}
        if mining:
            width = max(len(pool) for pool in data.same_path)
            result["same_rows"] = np.full((len(rows), width), -1, dtype=np.int32)
        else:
            result.update(top_scores=np.zeros((len(rows), depth), dtype=np.float32),
                          gold_ranks=np.zeros(len(rows), dtype=np.int32),
                          hybrid_gold_ranks=np.full(len(rows), np.iinfo(np.int32).max, dtype=np.int32))
    stage = "mine" if mining else "validation"
    model.eval()
    log(f"{stage}_encode", done=done, total=len(rows), products=size)
    cache = CatalogCache(model, tokens, config, device, dtype, catalog_device)
    batch = evaluation["query_batch"]
    last_save = done
    for start in range(done, len(rows), batch):
        stop = min(start + batch, len(rows))
        scores = score_catalog(cache, rows[start:stop], size)
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"Non-finite {stage} scores")
        if not mining:
            indices, values, ranks = rank_batch(scores, data.gold[rows[start:stop]], depth)
            result["top_rows"][start:stop] = indices
            result["top_scores"][start:stop] = values
            result["gold_ranks"][start:stop] = ranks
        for i, query in enumerate(rows[start:stop], start):
            if mining:
                eligible = data.eligible(data.random, query)
                chosen = eligible[deterministic_top_k(scores[i - start, eligible], min(depth, len(eligible)))]
                result["top_rows"][i, :len(chosen)] = chosen
                same = data.eligible(data.same_path[data.labels[query]], query)
                result["same_rows"][i, :len(same)] = select_by_score(scores[i - start, same], same, len(same))
            dense = result["top_rows"][i, :options["source_depth"]]
            lexical = bm25[i]
            combined = fusion_rank(dense[dense >= 0], lexical[lexical >= 0],
                                   options["rrf_constant"], options["bm25_weight"])
            result["hybrid_rows"][i, :len(combined)] = combined
            if not mining:
                hit = np.flatnonzero(combined == data.gold[query])
                if hit.size:
                    result["hybrid_gold_ranks"][i] = hit[0] + 1
        if stop - last_save >= options["progress_every"] or stop == len(rows):
            atomic_npz(path, identity=identity, query_rows=rows, done=stop, **result)
            last_save = stop
            log(f"{stage}_progress", done=stop, total=len(rows))
    return result


def validation_metrics(result, data, config):
    k = config["evaluation"]["select_k"]
    dense = metrics(result["gold_ranks"], k)
    hybrid = metrics(result["hybrid_gold_ranks"], k)
    for values, key in ((dense, "gold_ranks"), (hybrid, "hybrid_gold_ranks")):
        values["recall@50"] = float((result[key] <= 50).mean())
    hybrid["union_coverage"] = float((result["hybrid_gold_ranks"] <= len(data.catalog)).mean())
    return {"dense": dense, "hybrid": hybrid}
