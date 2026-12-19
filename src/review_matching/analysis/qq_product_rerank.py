"""Test a direct product-text score at two depths on the archived QQ development run."""

import argparse
from collections import Counter
from dataclasses import replace

import numpy as np

from ..common.io import (
    atomic_npz, check_hashes, file_sha256, fingerprint, read_json, resolve, save_json, verify_originals,
)
from ..common.runs import lock_run, log
from ..data.processed import ProcessedSource
from ..postprocess.calibration import fused
from ..postprocess.column_norm import column_penalty, top_ten
from ..postprocess.meta_evidence import bootstrap
from ..postprocess.overlap_evidence import fit_logistic
from ..postprocess.review_memory import tfidf_rows, tfidf_vocabulary
from ..reranker.qq_boundary import load_arrays
from ..reranker.qq_boundary_kaggle import development_view, rank_bounds
from ..retrieval.bm25 import BM25Config, BM25Index, catalog_text


DEPTHS = (50, 100)
FEATURES = ("metadata_bm25", "name_bm25", "single_review_max_bm25", "name_unigram_bigram_cosine")


def replay_development(packet_root, returned, cache, *, include_precolumn=False):
    packet = packet_root / "packet"
    plan = read_json(packet / "plan.json")
    receipt = read_json(returned / "predictions.json")
    cache_receipt = read_json(cache / "summary.json")
    plan_id = fingerprint(plan)
    if (receipt["plan_identity"] != plan_id or cache_receipt["plan_sha256"] != plan_id or receipt["smoke"]
            or receipt["r2_checkpoint_sha256"] != plan["r2_sha256"]
            or receipt["qq_checkpoint_sha256"]["old_qq"] != plan["old_qq_sha256"]):
        raise ValueError("Expected the matched full development scores")
    check_hashes(packet_root, {"labels.npz": plan["label_sha256"],
                               "packet/development.npz": plan["hashes"]["development.npz"]})
    check_hashes(returned, {"predictions.npz": receipt["predictions_sha256"]})
    check_hashes(cache, cache_receipt["score_cache_sha256"])
    labels = load_arrays(packet_root / "labels.npz")
    data = load_arrays(packet / "development.npz")
    predictions = load_arrays(returned / "predictions.npz")
    if not (np.array_equal(labels["queries"], data["queries"])
            and np.array_equal(labels["queries"], predictions["queries"])):
        raise ValueError("Query order differs between predictions and labels")
    tail_file = cache / "tail.npz"
    tail = load_arrays(tail_file)
    if (tail["identity"].item() != fingerprint([plan_id, plan["r2_sha256"], False])
            or tail["scores"].shape != (len(labels["queries"]), data["candidates"].shape[1]-data["head"].shape[1])
            or not np.isfinite(tail["scores"]).all()):
        raise ValueError("Incorrect development tail scores")
    items, base, adjusted, top, refs, slope = development_view(plan, data, tail["scores"])
    wanted = np.column_stack((refs, data["centers"]))
    qr, rc = np.where(wanted >= 0)
    keys, inverse = np.unique(qr * len(data["orders"]) + wanted[qr, rc], return_inverse=True)
    if len(keys) != receipt["pairs_per_qq_model"]:
        raise ValueError("Archived QQ pair count changed")
    identity = [plan_id, file_sha256(tail_file), plan["old_qq_sha256"], False]
    block = plan["settings"]["inference"]["block_size"]
    shards = []
    for worker in range(2):
        shard = load_arrays(cache / f"dev_old_{worker}.npz")
        lo, hi = rank_bounds(len(keys), worker, 2)
        if (shard["identity"].item() != fingerprint([identity, "dev_old", len(keys), worker, 2, block])
                or shard["scores"].shape != (hi-lo,) or not np.isfinite(shard["scores"]).all()):
            raise ValueError("QQ cache shard has the wrong identity or length")
        shards.append(shard["scores"])
    values = np.zeros(wanted.shape, dtype=np.float64)
    values[qr, rc] = np.concatenate(shards)[inverse]
    width = refs.shape[1]
    delta = np.where(refs >= 0, values[:, :width] - values[:, width:].mean(axis=1, keepdims=True), 0)
    qq = base.copy()
    np.put_along_axis(qq, top, adjusted + slope * delta, axis=1)

    def normalize(scores):
        values, penalty, _ = column_penalty(items, scores, plan["catalog_size"], 1.)
        return values - plan["column_strength"] * penalty

    baseline = normalize(qq)
    if (not np.array_equal(top_ten(items, baseline), predictions["old_qq"])
            or not np.array_equal(top_ten(items, normalize(base)), predictions["r2"])):
        raise ValueError("Score replay differs from the archived ordered Top-10 predictions")
    # Both arms select their candidates before QQ and column normalization.
    indices = np.argsort(-base, axis=1, kind="stable")[:, :max(DEPTHS)]
    inputs = {"plan_sha256": plan_id, "predictions_sha256": receipt["predictions_sha256"],
              "cache_sha256": cache_receipt["score_cache_sha256"]}
    result = (plan, inputs, labels, data["orders"], items, baseline, indices)
    return (*result, qq) if include_precolumn else result


def phrase_bag(tokens):
    # The word tokenizer never emits a null separator.
    bag = Counter(tokens)
    bag.update(f"{left}\0{right}" for left, right in zip(tokens, tokens[1:]))
    return bag


def direct_features(catalog, reviews, rows, config):
    metadata = BM25Index(catalog, config)
    name_config = replace(config, product_fields=("title", "store"))
    names = BM25Index(catalog, name_config)
    name_bags = [phrase_bag(names.tokenize(catalog_text(row, name_config.product_fields))) for row in catalog]
    # Omit terms absent from the catalog from both the vector and its normalization.
    vocab, idf = tfidf_vocabulary(name_bags, 1, 1.0)
    name_vectors = tfidf_rows(name_bags, vocab, idf)
    query_bags = []
    for bundle in reviews:
        bag = Counter()
        for review in bundle:
            bag.update(phrase_bag(names.tokenize(review)))
        query_bags.append(bag)
    query_vectors = tfidf_rows(query_bags, vocab, idf)
    scores = np.empty((*rows.shape, len(FEATURES)), dtype=np.float64)
    for q, (bundle, candidates) in enumerate(zip(reviews, rows, strict=True)):
        combined = config.review_separator.join(bundle)
        scores[q, :, 0] = np.log1p(metadata.score(combined)[0][candidates])
        scores[q, :, 1] = np.log1p(names.score(combined)[0][candidates])
        scores[q, :, 2] = np.log1p(np.max([metadata.score(text)[0][candidates] for text in bundle], axis=0))
        scores[q, :, 3] = (name_vectors[candidates] @ query_vectors[q].T).toarray().ravel()
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite direct metadata evidence")
    return scores


def apply_score(items, baseline, indices, direct, depth, strength):
    scores = baseline.copy()
    selected = indices[:, :depth]
    adjusted = np.take_along_axis(baseline, selected, axis=1) + strength * direct[:, :depth]
    np.put_along_axis(scores, selected, adjusted, axis=1)
    return top_ten(items, scores)


def paired_result(control, result, attached):
    delta = result.astype(np.int8) - control
    return {"queries": len(result), "recall_at_10": float(result.mean()),
            "hits": int(result.sum()), "wins": int((delta == 1).sum()), "losses": int((delta == -1).sum()),
            "delta_pp": float(delta.mean() * 100), "ci95_pp": bootstrap(delta * 100, 10_000, 42),
            "wins_without_reference": int(((delta == 1) & ~attached).sum()),
            "losses_without_reference": int(((delta == -1) & ~attached).sum())}


def compare_depths(items, baseline, indices, direct, labels, count, strengths):
    gold = labels["gold"]
    # Use the same Top-100 anchor even for the Top-50 arm. Unscored baseline candidates keep their scores.
    direct = direct - np.median(direct, axis=1, keepdims=True)
    base_rank = top_ten(items, baseline)
    base_hits = (base_rank == gold[:, None]).any(axis=1)
    strengths = sorted(set([0., *strengths]))
    predictions = {}
    fit_results = []
    for strength in strengths:
        ranked = {depth: apply_score(items, baseline, indices, direct, depth, strength) for depth in DEPTHS}
        predictions[strength] = ranked
        counts = {str(depth): int((rank[:count] == gold[:count, None]).any(axis=1).sum())
                  for depth, rank in ranked.items()}
        fit_results.append({"strength": strength, "hits": counts})
    best = max(fit_results, key=lambda r: sum(r["hits"].values()))["strength"]
    best_nonzero = max((r for r in fit_results if r["strength"] > 0),
                       key=lambda r: sum(r["hits"].values()))["strength"]
    ass = slice(count, None)
    attached = labels["attached"][ass]
    control = base_hits[ass]
    comparisons = {}
    for label, strength in (("fit_selected", best), ("best_nonzero_on_fit", best_nonzero)):
        hits = {str(d): (predictions[strength][d][ass] == gold[ass, None]).any(1) for d in DEPTHS}
        comparisons[label] = {"strength": strength,
                              "vs_old_qq": {d: paired_result(control, h, attached) for d, h in hits.items()},
                              "top100_vs_top50": paired_result(hits["50"], hits["100"], attached)}
    if any(not np.array_equal(predictions[0.][depth], base_rank) for depth in DEPTHS):
        raise ValueError("The zero-coefficient control must exactly reproduce existing QQ")
    arrays = {"queries": labels["queries"], "candidates": np.take_along_axis(items, indices, axis=1),
              "direct_score": direct, "old_qq": base_rank}
    for name, strength in (("selected", best), ("nonzero", best_nonzero)):
        arrays.update({f"{name}_{depth}": predictions[strength][depth] for depth in DEPTHS})
    fit_record = {"queries": count, "strength_selection": "sum of Top-50 and Top-100 hits; ties prefer smaller strength",
                  "grid": fit_results}
    assessment = {"existing_qq": paired_result(control, control, attached), "comparisons": comparisons}
    return arrays, fit_record, assessment


def pinned_text_inputs(data_config, plan, labels):
    stage1 = read_json(resolve(data_config))
    source = ProcessedSource(stage1["data_dir"], stage1["data_manifest_sha256"])
    catalog, catalog_sha = source("catalog")
    train, train_sha = source("train_gold")
    if (train_sha != plan["source_sha256"] or len(catalog) != plan["catalog_size"]
            or any(train[q]["item_id"] != catalog[g]["item_id"]
                   for q, g in zip(labels["queries"], labels["gold"], strict=True))):
        raise ValueError("Catalog and review positions differ from the archived candidate plan")
    return catalog, train, {"catalog_sha256": catalog_sha, "train_gold_sha256": train_sha}, stage1["product_fields"]


def run(args, output):
    verified = verify_originals()
    plan, inputs, labels, orders, items, baseline, indices = replay_development(
        resolve(args.development), resolve(args.predictions), resolve(args.cache))
    catalog, train, hashes, _ = pinned_text_inputs(args.data_config, plan, labels)
    reviews = [[train[q]["reviews"][int(j)]["text"] for j in orders[q, :3]] for q in labels["queries"]]
    shortlist = np.take_along_axis(items, indices, axis=1)
    config = BM25Config.load(resolve(args.bm25_config))
    log("product_rerank_scoring", queries=len(reviews), candidates=shortlist.size)
    features = direct_features(catalog, reviews, shortlist, config)
    count = plan["fit_queries"]
    l2 = read_json(resolve(args.probe_config))["logistic_l2"]
    fit = fit_logistic(features[:count], shortlist[:count], labels["gold"][:count], l2)
    direct = fused(features, fit)
    arrays, fit_record, assessment = compare_depths(items, baseline, indices, direct, labels, count, args.strengths)
    scores_path = output / "scores.npz"
    atomic_npz(scores_path, **arrays)
    return {"originals_verified": verified, "inputs": inputs | hashes,
            "direct_model": {"features": list(FEATURES), "fields": list(config.product_fields), "reviews": 3,
                             "fit_l2": l2, "fit_parameters": [p.tolist() for p in fit],
                             "bm25": config.to_dict()},
            "application": "add centered direct logit to archived post-column-normalization old QQ score only within pre-QQ R2 fusion depth",
            "fit": fit_record, "assessment": assessment,
            "pairs_scored": int(shortlist.size), "artifact_sha256": {scores_path.name: file_sha256(scores_path)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", default="runs/qq_boundary_dev_20261216")
    parser.add_argument("--predictions", default="runs/qq_boundary_return_20261216")
    parser.add_argument("--cache", default="runs/qq_boundary_final_rank_audit_20261216")
    parser.add_argument("--data-config", default="configs/contriever_maxsim_server.json")
    parser.add_argument("--bm25-config", default="configs/bm25.json")
    parser.add_argument("--probe-config", default="configs/modernbert_overlap_probe.json")
    parser.add_argument("--strengths", type=float, nargs="+", default=[.125, .25, .5, 1.])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not all(np.isfinite(x) and x > 0 for x in args.strengths):
        parser.error("--strengths must contain positive finite values")
    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with lock_run(output):
        output.mkdir(exist_ok=False)
        report = run(args, output)
        save_json(output / "summary.json", report)
        log("product_rerank_finished", assessment=report["assessment"])
