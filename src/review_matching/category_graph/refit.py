"""Train the locked graph recipe at two data sizes and export matched submissions."""

import time

import numpy as np
import torch

from ..bm25 import BM25Config, BM25Index
from ..dense import validate_vectors
from ..dense_experiment import check_hashes, read_json, resolve, write_json
from ..dense_submission import write_submission
from ..encoder_data import file_sha256
from ..ltr_data import load_embeddings
from ..paths import project_path
from .boundary import cached_candidates, load_graph, ranking_data, restore_model
from .experiment import build_candidates, fusion_scores
from .model import fit_ranker, rerank_scores


REFIT_MODELS = ("refit_14400", "refit_20000")


def verified_selection(compare):
    selected = read_json(compare / "summary.json")
    if selected["status"] != "complete" or selected["smoke"]:
        raise ValueError("The refit needs a complete comparison on the fixed validation split")
    check_hashes(compare, selected["artifact_sha256"])
    reference = project_path("runs_dir") / selected["reference_run"]
    check_hashes(reference, {"summary.json": selected["reference_summary_sha256"]})
    settings = selected["fixed_recipe"]
    if settings["epochs"] < 1:
        raise ValueError("Expected a trained recipe with at least one epoch")
    torch.set_num_threads(settings["threads"])
    torch.set_float32_matmul_precision("highest")
    return reference, settings


def lexical_index(catalog, config, reference):
    bm25_path = resolve(config["bm25_config"])
    expected = read_json(reference / "sources.json")["bm25_config_sha256"]
    check_hashes(bm25_path.parent, {bm25_path.name: expected})
    return BM25Index(catalog, BM25Config.load(bm25_path))


def query_means(config, dataset, rows, dimensions):
    encoder = resolve(config["encoder_run"])
    manifest = read_json(encoder / config["encoder_manifest"])["artifact_sha256"]
    name = f"{dataset}/queries.npy"
    check_hashes(encoder, {name: manifest[name]})
    means = np.load(encoder / name, mmap_mode="r", allow_pickle=False)
    validate_vectors(means, (rows, dimensions))
    return means


def refit_models(compare, output, smoke=False):
    started = time.perf_counter()
    reference, settings = verified_selection(compare)
    config, report, catalog, rows, features, reviews, _, gold, split, tree, head, labels = load_graph(reference)
    candidates, base, targets = cached_candidates(reference, gold)
    if smoke:
        # Include real retrieval misses to exercise their training-only path.
        chosen = np.r_[split["train"][:128].numpy(), np.flatnonzero(targets < 0)[:8]]
        chosen = np.unique(chosen)
        split_train = torch.from_numpy(np.searchsorted(chosen, split["train"][:128].numpy()))
        rows = [rows[q] for q in chosen]
        candidates, base, targets, reviews, gold = (array[chosen] for array in (candidates, base, targets, reviews, gold))
    else:
        chosen = np.arange(len(rows))
        split_train = split["train"]
    missing = np.flatnonzero(targets < 0)
    if len(missing):
        means = query_means(config, "train_gold", len(split["train"]) + len(split["valid"]) + len(split["test"]), features[0].shape[1])
        bm25 = lexical_index(catalog, config, reference)
        missing_rows = [rows[q] for q in missing]
        print(f"Computing exact hybrid scores for {len(missing)} training positives outside Top-{config['candidate_depth']}", flush=True)
        for offset, scores in fusion_scores(bm25, missing_rows, features[0], torch.from_numpy(reviews[missing]),
                                            torch.from_numpy(means[chosen[missing]]), config):
            q = missing[offset]
            candidates[q, -1] = gold[q]
            base[q, -1] = scores[gold[q]]
            targets[q] = candidates.shape[1] - 1
        del bm25
    del rows, catalog
    np.testing.assert_array_equal(candidates[np.arange(len(gold)), targets], gold)
    data = ranking_data(config, report, candidates, base, reviews, tree, head, labels, targets)
    del reviews, candidates, base, targets, labels

    models = {}
    for name, train in zip(REFIT_MODELS, (split_train, torch.arange(len(gold))), strict=True):
        _, _, fit = fit_ranker(name, features, data, {"train": train}, settings, config["seed"], output)
        if fit["train_queries_with_positive"] != len(train):
            raise ValueError("Refit dropped labeled queries")
        checkpoint = output / f"{name}.pt"
        restore_model(checkpoint, settings, features)
        models[name] = {**fit, "checkpoint": checkpoint.name,
                        "injected_training_positives": int(np.isin(train.numpy(), missing).sum())}
    result = {"status": "complete", "smoke": smoke, "comparison_run": compare.name,
              "comparison_summary_sha256": file_sha256(compare / "summary.json"),
              "reference_summary_sha256": file_sha256(reference / "summary.json"),
              "fixed_recipe": settings, "models": models, "anchor_count": report["anchor_count"],
              "scope": "Fixed original LoRA vectors and 14400 graph anchors. Both refits use the same training-only positive injection and epoch count. No local evaluation of the all-label model.",
              "seconds": time.perf_counter() - started,
              "artifact_sha256": {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()}}
    write_json(output / "summary.json", result)
    return result


@torch.inference_mode()
def submission_predictions(model, features, data, settings):
    projected = model.product_vectors(features)
    batches = []
    for rows in torch.arange(len(data["reviews"])).split(settings["batch_size"]):
        ids = data["candidates"][rows].numpy()
        scores = rerank_scores(model, projected, data, rows, settings["temperature"]).numpy()
        order = np.lexsort((ids, -scores), axis=1)[:, :10]
        batches.append(np.take_along_axis(ids, order, axis=1))
    return np.concatenate(batches)


def export_refits(refit, baseline_submission, output, smoke=False):
    started = time.perf_counter()
    run = read_json(refit / "summary.json")
    if run["status"] != "complete" or (run["smoke"] and not smoke):
        raise ValueError("Expected a matching completed refit")
    check_hashes(refit, run["artifact_sha256"])
    compare = project_path("runs_dir") / run["comparison_run"]
    check_hashes(compare, {"summary.json": run["comparison_summary_sha256"]})
    reference, settings = verified_selection(compare)
    if settings != run["fixed_recipe"]:
        raise ValueError("Refit recipe changed")
    config, report, catalog, labeled, features, train_reviews, ids, gold, split, tree, head, labels = load_graph(reference)
    del labeled, train_reviews, gold, split
    test_catalog, rows, _, reviews, test_catalog_ids, test_ids = load_embeddings(config, "test_queries")
    del test_catalog
    if ids != test_catalog_ids:
        raise ValueError("Catalog order differs between graph and test")
    means = query_means(config, "test_queries", len(rows), features[0].shape[1])
    baseline = read_json(baseline_submission / "summary.json")
    if baseline["method"] != f"score_minmax_w{config['bm25_weight']:g}" or baseline["input_data"] != read_json(reference / "sources.json")["input_data"]:
        raise ValueError("Test reference does not match the graph baseline")
    check_hashes(baseline_submission, baseline["artifact_sha256"])
    if smoke:
        rows, reviews, means, test_ids = rows[:32], reviews[:32], means[:32], test_ids[:32]
    index = lexical_index(catalog, config, reference)
    del catalog
    print(f"Scoring the same {len(rows)} test queries once for both refits", flush=True)
    candidates, base, _ = build_candidates(index, rows, features[0], torch.from_numpy(np.array(reviews)),
                                           torch.from_numpy(np.array(means)), None, config)
    del index, rows, means
    prior_top10 = np.load(baseline_submission / "top_indices.npy", allow_pickle=False)[:len(test_ids)]
    np.testing.assert_array_equal(candidates[:, :10], prior_top10)
    print("Replayed every baseline test Top-10 before graph reranking", flush=True)
    np.savez_compressed(output / "test_candidates.npz", candidates=candidates, base=base, query_ids=test_ids)
    data = ranking_data(config, report, candidates, base, reviews, tree, head, labels)
    submissions = {}
    for name, trained in run["models"].items():
        model = restore_model(refit / trained["checkpoint"], settings, features)
        indices = submission_predictions(model, features, data, settings)
        filename = f"graph_boundary_{name}_submission.csv"
        staging = output / (filename + ".tmp")
        validation = write_submission(staging, test_ids, ids, indices)
        staging.replace(output / filename)
        submissions[name] = {"filename": filename, "train_queries": trained["train_queries_with_positive"],
                             "sha256": file_sha256(output / filename), "validation": validation,
                             "queries_with_top10_membership_change_vs_hybrid": int((np.sort(indices, 1) != np.sort(prior_top10, 1)).any(1).sum())}
    result = {"status": "complete", "smoke": smoke, "refit_run": refit.name,
              "refit_summary_sha256": file_sha256(refit / "summary.json"),
              "baseline_summary_sha256": file_sha256(baseline_submission / "summary.json"),
              "fixed_recipe": settings, "baseline_test_replay_queries": len(test_ids), "submissions": submissions,
              "seconds": time.perf_counter() - started,
              "artifact_sha256": {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()}}
    write_json(output / "summary.json", result)
    return result
