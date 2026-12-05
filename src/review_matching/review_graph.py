"""Build review-neighbor edges and compare retrieval under fixed candidate budgets."""

import argparse
from time import sleep
from types import SimpleNamespace

import numpy as np
import torch

from .bm25 import deterministic_top_k
from .category_hierarchy import seed_runtime
from .contriever_hybrid import rank_bm25
from .contriever_maxsim_data import fingerprint
from .contriever_stage2_mining import fusion_rank
from .contriever_stage2_rrf import load_policy, stage2_candidates, stage2_order
from .contriever_submission import aggregation_catalog_source, frozen_catalog_vectors, load_progress, rank_scores
from .dense_experiment import read_json, resolve
from .document_expansion_evaluation import Evidence
from .encoder_data import file_sha256, load_source, query_texts
from .lora_training import run_directory
from .maxsim_experiment import atomic_npz
from .modernbert_candidates import lock_run, run_folder, save_json, valid_rows
from .overlap_split import review_orders, take_reviews
from .review_memory import verify_originals
from .submission_postprocess import checked_file
from .zeroshot_biencoder import encode_texts, load_encoder


def inputs(cfg, smoke):
    catalog, catalog_sha = load_source("catalog")
    train, train_sha = load_source("train_gold")
    product = {row["item_id"]: i for i, row in enumerate(catalog)}
    gold = np.array([product[row["item_id"]] for row in train], dtype=np.int32)
    folder = resolve(cfg["probe_run"])
    probe_summary = read_json(folder / "summary.json")
    receipt = read_json(folder / "execution.json")
    hashes = receipt["retrieval"]["inputs"]
    if (hashes["catalog_sha256"] != catalog_sha or hashes["train_gold_sha256"] != train_sha
            or probe_summary["status"] != "complete" or fingerprint(receipt) != probe_summary["identity"]):
        raise ValueError("Probe receipt differs from the verified processed inputs")
    probe = checked_file(folder, probe_summary, "probe_candidates.npz")
    with np.load(probe, allow_pickle=False) as data:
        ids, base, chosen = (data[name] for name in ("query_rows", "rows", "probe_reviews"))
        if data["identity"].item() != probe_summary["identity"]:
            raise ValueError("Candidate identity differs from probe receipt")
    overlap = resolve(cfg["overlap_run"])
    overlap_summary = read_json(overlap / "summary.json")
    masks_file = checked_file(overlap, overlap_summary, "fusion.npz")
    options = read_json(resolve(cfg["overlap_config"]))
    rates = [str(rate) for rate in options["overlap_rates"]]
    orders = review_orders(len(train), options["seed"])
    with np.load(masks_file, allow_pickle=False) as saved:
        query_rows = saved["query_rows"]
        if (not np.array_equal(np.sort(query_rows), ids)
                or not np.array_equal(orders[ids, :3], chosen)
                or not np.array_equal(gold[query_rows], saved["gold"])
                or len(np.unique(gold)) != len(gold)
                or receipt["probe"] != {"seed": options["seed"], "probe_reviews": 3}):
            raise ValueError("Probe, overlap masks and data do not align")
        present = {rate: saved[f"present_{round(float(rate)*100)}"] for rate in rates}
    sources, sources_sha = [], []
    for name in ("dense", "bm25", "stage2"):
        path = folder / f"probe_{name}_ranks.npz"
        with np.load(path, allow_pickle=False) as saved:
            rows = saved["rows"]
            depth = receipt["retrieval"]["fusion"]["bm25_depth" if name == "bm25" else "dense_depth"]
            if (saved["identity"].item() != probe_summary["identity"] or int(saved["done"]) != len(ids)
                    or not valid_rows(rows, len(ids), depth, len(catalog))):
                raise ValueError(f"Incomplete or invalid probe ranks: {name}")
            sources.append(rows)
        sources_sha.append(file_sha256(path))
    policy = load_policy(cfg["stage2_policy"])
    if receipt["stage2_rrf"] != policy:
        raise ValueError("Probe uses a different RRF policy")
    expanded = stage2_candidates(*sources, cfg["base_depth"] + cfg["proposals"], policy)
    if not np.array_equal(expanded[:, :base.shape[1]], base):
        raise ValueError("Reconstructed ranks do not preserve the archived Top-200")
    train_rows = np.setdiff1d(np.arange(len(train)), query_rows)
    fit_count = overlap_summary["fit_queries"]
    sample = np.arange(len(query_rows))
    if smoke:
        sample = np.r_[sample[:16], sample[fit_count:fit_count + 16]]
        fit_count = 16
    query_rows = query_rows[sample]
    position = np.searchsorted(ids, query_rows)
    source = {"inputs": hashes, "probe": file_sha256(probe), "source_ranks": sources_sha,
              "overlap": file_sha256(masks_file), "policy": policy}
    with np.load(checked_file(folder, probe_summary, "probe_epoch_02_logits.npz"), allow_pickle=False) as saved:
        if (saved["identity"].item() != probe_summary["identity"] or int(saved["completed"]) != len(ids)
                or saved["scores"].shape != base.shape or not np.isfinite(saved["scores"]).all()):
            raise ValueError("Incomplete baseline CE logits")
        baseline = saved["scores"][position]
    return SimpleNamespace(
        catalog=catalog, train=train, products=gold, queries=query_rows, fit_count=fit_count,
        label=gold[query_rows], present={key: mask[sample] for key, mask in present.items()},
        base=expanded[position], sources=[r[position] for r in sources], policy=policy,
        references=[take_reviews(row, order[3:]) for row, order in zip(train, orders, strict=True)],
        probes=[take_reviews(train[q], orders[q, :3]) for q in query_rows],
        train_rows=train_rows, baseline=baseline, options=options, source=source,
        lexical_policy=receipt["retrieval"]["policy"],
    )


def split_positions(data):
    return (np.arange(data.fit_count), np.arange(data.fit_count, len(data.queries)))


def keep_references(data, positions, rate):
    keep = np.zeros(len(data.train), dtype=bool)
    keep[data.train_rows] = True
    keep[data.queries[positions][data.present[rate][positions]]] = True
    return keep


def memory(data):
    return Evidence(data.references, data.probes, data.products, data.train_rows,
                    read_json(resolve(data.options["tfidf_config"])))


def neighbors(data, evidence, count):
    result = {}
    for rate in data.present:
        owners = np.full((len(data.queries), count), -1, dtype=np.int32)
        similarity = np.zeros(owners.shape, dtype=np.float64)
        for positions in split_positions(data):
            bank = np.flatnonzero(keep_references(data, positions, rate))
            vectors = evidence.bank[bank].T.tocsc()
            for start in range(0, len(positions), evidence.chunk):
                select = positions[start:start + evidence.chunk]
                scores = (evidence.queries[select] @ vectors).toarray()
                for i, score in zip(select, scores, strict=True):
                    nearest = deterministic_top_k(score, count)
                    nearest = nearest[score[nearest] > 0]
                    owners[i, :len(nearest)], similarity[i, :len(nearest)] = bank[nearest], score[nearest]
        result[rate] = (owners, similarity)
    return result


def requested_owners(graph):
    owners = np.unique(np.concatenate([owner.ravel() for owner, _ in graph.values()]))
    return owners[owners >= 0]


def prepare(cfg, data, output):
    graph = neighbors(data, memory(data), cfg["neighbors"])
    owners = requested_owners(graph)
    atomic_npz(output / "neighbors.npz", queries=data.queries, references=owners,
               **{f"{kind}_{rate}": array for rate, pair in graph.items()
                  for kind, array in zip(("owners", "similarity"), pair, strict=True)})
    print(f"Prepared {len(data.queries)} probes and {len(owners)} distinct reference owners", flush=True)


def read_neighbors(data, output):
    with np.load(output / "neighbors.npz", allow_pickle=False) as saved:
        graph = {rate: (saved[f"owners_{rate}"], saved[f"similarity_{rate}"]) for rate in data.present}
        owners = saved["references"]
        if not np.array_equal(saved["queries"], data.queries) or not np.array_equal(owners, requested_owners(graph)):
            raise ValueError("Neighbor artifact differs from the probe cohort")
    for rate, (rows, similarity) in graph.items():
        valid = rows >= 0
        if (rows.shape != similarity.shape or len(rows) != len(data.queries)
                or np.any((rows < -1) | (rows >= len(data.train)))
                or not np.isfinite(similarity).all() or np.any(similarity[valid] <= 0)
                or np.any(similarity[~valid] != 0)):
            raise ValueError(f"Invalid saved neighbors: overlap {rate}")
        for positions in split_positions(data):
            visible = keep_references(data, positions, rate)
            selected = rows[positions]
            if not visible[selected[selected >= 0]].all():
                raise ValueError(f"Hidden references entered the search: overlap {rate}")
    return graph, owners


def search_inputs(data, output, smoke):
    _, owners = read_neighbors(data, output)
    # The reference and direct-probe alternatives share the same index and score policy.
    queries = [data.references[i] for i in owners] + data.probes
    catalog = data.catalog[:512] if smoke else data.catalog
    identity = fingerprint([read_json(output / "execution.json"), file_sha256(output / "neighbors.npz")])
    return owners, queries, catalog, identity


def seed_catalog_cache(cfg, catalog, data, encoder_config, output, identity, smoke):
    """Reuse only verified archived contiguous shards. Missing shards are encoded normally."""
    source = resolve(cfg["catalog_source"])
    if smoke or not (source / "execution.json").is_file():
        return cfg["catalog_block"]
    contract = {"input_hashes": data.source["inputs"], "smoke": False, "catalog": len(catalog),
                "zero_shot_reference_sha256": file_sha256(resolve(encoder_config)), "dtype": "float32"}
    archive = aggregation_catalog_source(source, contract)
    block = archive["block"]
    for start in range(0, len(catalog), block):
        name = f"zero_shot_catalog_{start:05d}.npz"
        if (output / name).is_file() or not (source / name).is_file():
            continue
        with np.load(source / name, allow_pickle=False) as saved:
            vectors = saved["vectors"]
            if (saved["identity"].item() != archive["identity"] or vectors.dtype != np.float32
                    or vectors.shape != (min(block, len(catalog) - start), 768)
                    or not np.isfinite(vectors).all()):
                raise ValueError(f"Invalid archived catalog shard: {name}")
            atomic_npz(output / name, identity=identity, vectors=vectors)
    return block


@torch.inference_mode()
def dense_search(cfg, data, output, device, smoke):
    _, queries, catalog, identity = search_inputs(data, output, smoke)
    path = output / "dense.npz"
    depth = cfg["search_depth"]
    ranks, done = load_progress(path, identity, len(queries), depth, len(catalog))
    if done == len(ranks):
        return
    options = read_json(resolve(cfg["encoder_config"]))
    spec = options["models"]["contriever"]
    encoder = load_encoder(spec, options, device, "float32", cfg["encode_batch"], str(resolve(cfg["cache_dir"])),
                           local_files_only=True)
    if encoder.resolved_revision != spec["revision"]:
        raise ValueError("Frozen encoder did not load its pinned revision")
    block = seed_catalog_cache(cfg, catalog, data, cfg["encoder_config"], output, identity, smoke)
    products = frozen_catalog_vectors({"zero_shot_catalog_block": block}, catalog, encoder, spec,
                                      output, identity, torch.device(device))
    for start in range(done, len(queries), cfg["encode_block"]):
        end = min(start + cfg["encode_block"], len(queries))
        batch = queries[start:end]
        lengths = np.array([len(row["reviews"]) for row in batch])
        vectors, _ = encode_texts(encoder, query_texts(batch, "per_review"), prefix=encoder.settings.query_prefix)
        offsets = np.r_[0, lengths.cumsum()]
        averages = np.add.reduceat(vectors, offsets[:-1], axis=0) / lengths[:, None].astype(np.float32)
        scores = torch.from_numpy(averages).to(device) @ products.T
        ranks[start:end] = rank_scores(scores.cpu().numpy(), depth)
        atomic_npz(path, identity=identity, done=end, rows=ranks)
        print(f"Dense reference/probe search {end}/{len(queries)}", flush=True)


def ranked_references(cfg, data, output, smoke, *, lexical_only=False):
    owners, queries, catalog, identity = search_inputs(data, output, smoke)
    depth = cfg["search_depth"]
    lexical, finished = load_progress(output / "bm25.npz", identity, len(queries), depth, len(catalog))
    if finished != len(queries):
        raise ValueError("BM25 search is incomplete")
    if lexical_only:
        return owners, lexical[:len(owners), :cfg["reference_depth"]], lexical[len(owners):]
    dense, finished = load_progress(output / "dense.npz", identity, len(queries), depth, len(catalog))
    if finished != len(queries):
        raise ValueError("Frozen dense search is incomplete")
    fused = [fusion_rank(dr, br, cfg["rrf_constant"], 0.5) for dr, br in zip(dense, lexical, strict=True)]
    references = np.asarray([row[:cfg["reference_depth"]] for row in fused[:len(owners)]], dtype=np.int32)
    return owners, references.reshape(len(owners), cfg["reference_depth"]), fused[len(owners):]


def propagate(similarity, item_rows, constant):
    """Sparse two-hop sums and counts for one probe. Each neighbor ranks unique items."""
    items, inverse = np.unique(item_rows.ravel(), return_inverse=True)
    edges = similarity[:, None] / (constant + np.arange(1, item_rows.shape[1] + 1))
    weights = np.bincount(inverse, weights=edges.ravel(), minlength=len(items))
    support = np.bincount(inverse, minlength=len(items))
    order = np.lexsort((items, -weights))
    return items[order], weights[order], support[order]


def coverage(base, extended, target, proposals):
    inside = set(base)
    new = [int(p) for p in proposals if p not in inside]
    count = len(new)
    hit = target in inside
    return count, (hit or target in extended[:count], hit or target in new,
                   target in base[:len(base) - count] or target in new)


def summarize_coverage(hit, baseline, present):
    return {"hits": int(hit.sum()), "coverage": float(hit.mean()),
            "new_hits": int((hit & ~baseline).sum()), "lost_hits": int((baseline & ~hit).sum()),
            "new_hits_overlap": int((hit & ~baseline & present).sum()),
            "new_hits_no_overlap": int((hit & ~baseline & ~present).sum()),
            "lost_hits_overlap": int((baseline & ~hit & present).sum()),
            "lost_hits_no_overlap": int((baseline & ~hit & ~present).sum())}


def evaluate_candidates(cfg, data, output, graph, owners=None, ranks=None, direct=None, *, variant="full"):
    base_depth, cap, constant = (cfg[k] for k in ("base_depth", "proposals", "rrf_constant"))
    assess = split_positions(data)[1]
    results, arrays = {}, {"query_rows": data.queries, "base_rows": data.base}
    rrf_ranks = [{int(item): r for r, item in enumerate(stage2_order(sources, data.policy), 1)}
                 for sources in zip(*data.sources, strict=True)]
    for rate, (refs, similarities) in graph.items():
        arms = ("A",) if ranks is None else ("A", "B", "AB", "Direct")
        hits = {arm: np.zeros((len(data.queries), 3), dtype=bool) for arm in arms}
        counts = {arm: np.zeros(len(data.queries), dtype=np.int32) for arm in arms}
        proposed = {arm: np.full((len(data.queries), cap), -1, dtype=np.int32) for arm in arms}
        source_overlap = np.zeros((len(data.queries), 3), dtype=bool)
        candidates = data.base[:, :base_depth]
        baseline = (candidates == data.label[:, None]).any(1)
        for q, (ref, sim, base, target) in enumerate(zip(refs, similarities, candidates, data.label, strict=True)):
            valid = ref >= 0
            a = data.products[ref[valid]]
            pools = {"A": a}
            if ranks is not None:
                neighbor_ranks = ranks[np.searchsorted(owners, ref[valid])]
                b, _, _ = propagate(sim[valid], neighbor_ranks, constant)
                ab = fusion_rank(a, b, constant, 0.5)
                pools.update(B=b, AB=ab)
                supported_by_owner = ((a == target) & (neighbor_ranks == target).any(axis=1)).any()
                source_overlap[q] = (target in a[:cap], target in b[:cap],
                                     target in b[:cap] and supported_by_owner)
            tail = data.base[q, base_depth:]
            for arm, pool in pools.items():
                limit = min(cap, len(pool))
                proposed[arm][q, :limit] = pool[:limit]
                counts[arm][q], hits[arm][q] = coverage(base, tail, target, pool[:limit])
            if direct is not None:
                # Match AB's number of new pairs. RRF fills only where the alternate source
                # has run out of novel items available to score.
                inside = set(base)
                limit = counts["AB"][q]
                direct_pool = list(dict.fromkeys([int(p) for p in np.r_[direct[q], tail] if p not in inside]))[:limit]
                proposed["Direct"][q, :limit] = direct_pool
                counts["Direct"][q], hits["Direct"][q] = coverage(base, tail, target, direct_pool)
        before, present = baseline[assess], data.present[rate][assess]
        result = {"queries": len(assess), "base@200": int((data.base[assess, :200] == data.label[assess, None]).any(1).sum()),
                  "base@300": int(before.sum()),
                  "base@310": int((data.base[assess] == data.label[assess, None]).any(1).sum())}
        for arm, switches in hits.items():
            depth, append, replace = switches[assess].T
            result[arm] = {
                "additional_pairs": int(counts[arm][assess].sum()),
                "depth": summarize_coverage(depth, before, present),
                "append": summarize_coverage(append, before, present),
                "replace": summarize_coverage(replace, before, present),
                "append_only": int((append & ~depth).sum()), "depth_only": int((depth & ~append).sum()),
                "append_net_vs_depth": int(append.sum() - depth.sum()),
            }
            arrays[f"{arm}_{rate}"] = proposed[arm]
            arrays[f"{arm}_{rate}_rrf_rank"] = np.array(
                [[mapping.get(int(item), 0) for item in row]
                 for row, mapping in zip(proposed[arm], rrf_ranks, strict=True)], dtype=np.int32)
        if ranks is not None:
            from_a, from_b, own = source_overlap[assess][~before].T
            result["recovery_sources"] = {"both": int((from_a & from_b).sum()), "A_only": int((from_a & ~from_b).sum()),
                                          "B_only": int((from_b & ~from_a).sum()), "B_with_label_edge": int(own.sum())}
        if ranks is None:
            baseline200 = (data.base[assess, :200] == data.label[assess, None]).any(1)
            legacy = np.array([list(dict.fromkeys([*base[:190], *data.products[ref[ref >= 0]], *base[190:200]]))[:200]
                               for base, ref in zip(data.base[assess], refs[assess], strict=True)])
            result["legacy_replace_200"] = summarize_coverage((legacy == data.label[assess, None]).any(1),
                                                               baseline200, present)
        results[rate] = result
    focus = results[str(data.options["fit_overlap"])]
    passed = None
    if variant == "full" and len(assess) == 1000:
        passed = focus["AB"]["append_net_vs_depth"] >= cfg["ce_min_net_hits"]
    atomic_npz(output / f"candidates_{variant}.npz", **arrays)
    save_json(output / f"candidate_metrics_{variant}.json",
              {"rates": results, "minimum_net_hits": cfg["ce_min_net_hits"], "tail_gate": passed})
    print(f"Candidate evaluation ({variant}), tail gate: {passed}", flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "bm25", "dense", "evaluate-a", "evaluate", "top200",
                                         "evaluate-bm25", "top200-bm25", "finish"))
    parser.add_argument("--config", default="configs/review_graph.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--wait-for-dense", action="store_true", help="Wait for the active dense stage before finish")
    args = parser.parse_args()
    if args.wait_for_dense and args.mode != "finish":
        parser.error("--wait-for-dense applies only to finish")
    cfg = read_json(resolve(args.config))
    seed_runtime(42, args.threads)
    verify_originals()
    data = inputs(cfg, args.smoke)
    output = run_directory(args.run_id)
    provenance = {"settings": cfg, "configuration": file_sha256(resolve(args.config)),
                  "source": data.source, "encoder_config": file_sha256(resolve(cfg["encoder_config"])),
                  "overlap_config": file_sha256(resolve(cfg["overlap_config"])),
                  "memory_config": file_sha256(resolve(data.options["tfidf_config"])), "smoke": args.smoke}
    if args.mode == "prepare":
        with lock_run(output):
            run_folder(output, provenance, output.exists())
            if not (output / "neighbors.npz").is_file():
                prepare(cfg, data, output)
        return
    if read_json(output / "execution.json") != provenance:
        raise ValueError("Experiment configuration or input provenance changed")
    if args.mode == "bm25":
        _, queries, catalog, identity = search_inputs(data, output, args.smoke)
        with lock_run(output / "bm25"):
            rank_bm25(catalog, queries, data.lexical_policy, cfg["search_depth"], output / "bm25.npz", identity)
    elif args.mode == "dense":
        with lock_run(output / "dense"):
            dense_search(cfg, data, output, args.device, args.smoke)
    else:
        graph, owners = read_neighbors(data, output)
        if args.wait_for_dense:
            print("Waiting for the dense stage to release its run lock", flush=True)
            while True:
                try:
                    with lock_run(output / "dense"):
                        break
                except RuntimeError:
                    sleep(15)
        with lock_run(output / args.mode):
            if args.mode == "evaluate-a":
                evaluate_candidates(cfg, data, output, graph, variant="a_only")
                return
            lexical_only = args.mode.endswith("-bm25")
            owners, ranks, direct = ranked_references(cfg, data, output, args.smoke, lexical_only=lexical_only)
            if args.mode.startswith("evaluate") or args.mode == "finish":
                evaluate_candidates(cfg, data, output, graph, owners, ranks, direct,
                                    variant="bm25" if lexical_only else "full")
            if args.mode.startswith("top200") or args.mode == "finish":
                from .review_graph_ranking import evaluate_top200
                evaluate_top200(cfg, data, output, graph, owners, ranks, variant="bm25" if lexical_only else "full")


if __name__ == "__main__":
    main()
