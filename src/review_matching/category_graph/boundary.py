"""Controlled Top-10 boundary-loss experiments using the saved graph and pools."""

import time

import numpy as np
import torch
from torch.nn import functional as F

from ..data_contract import current_data_identity
from ..dense import paired_comparison, rank_metrics
from ..dense_experiment import check_hashes, read_json, resolve, write_json
from ..encoder_data import file_sha256
from ..lora_model import CategoryTree, ConditionalCategoryHead
from ..ltr_data import load_embeddings
from ..paths import project_path
from .model import CategoryGraphRanker, category_matches, category_probabilities, fit_ranker, predict


def load_graph(reference):
    report = read_json(reference / "summary.json")
    if report["status"] != "complete" or report["smoke"]:
        raise ValueError("Expected a completed full category-graph run")
    check_hashes(reference, report["artifact_sha256"])
    sources = read_json(reference / "sources.json")
    check_hashes(reference / "code", sources["source_code_sha256"])
    config = read_json(reference / "config.json")
    encoder = resolve(config["encoder_run"])
    lora = resolve(config["lora_run"])
    check_hashes(encoder, {config["encoder_manifest"]: sources["encoder_manifest_sha256"]})
    check_hashes(lora, sources["lora_artifact_sha256"])
    if current_data_identity(verify_files=True) != sources["input_data"]:
        raise ValueError("Graph cache does not match current processed data")
    catalog, rows, products, reviews, ids, _ = load_embeddings(config, "train_gold")
    split = {name: torch.tensor(values) for name, values in read_json(lora / "splits.json").items()}
    if not torch.equal(torch.cat(list(split.values())).sort().values, torch.arange(len(rows))):
        raise ValueError("Graph split does not cover the labeled rows exactly")
    positions = {item: i for i, item in enumerate(ids)}
    gold = np.array([positions[row["item_id"]] for row in rows])
    tree = CategoryTree.from_text((project_path("raw_data_dir") / "category_taxonomy.txt").read_text(encoding="utf-8-sig"))
    head_config = read_json(lora / "config.json")["category"]
    head = ConditionalCategoryHead(products.shape[1], tree, head_config["hidden_dim"],
                                   head_config["dropout"], head_config["level_weights"])
    head.load_state_dict(torch.load(lora / "category_head.pt", weights_only=True, map_location="cpu"))
    head.eval()
    labels = torch.full((len(products), 4), -1, dtype=torch.long)
    labels[gold[split["train"]]] = tree.labels([rows[q]["category_path"] for q in split["train"].tolist()])
    neighbors = torch.from_numpy(np.load(reference / "product_neighbors.npy", allow_pickle=False))
    if neighbors.shape != (len(products), config["neighbors"]) or (neighbors == torch.arange(len(products))[:, None]).any():
        raise ValueError("Invalid cached product graph")
    neighbor_labels = labels[neighbors]
    if (neighbor_labels < 0).any():
        raise ValueError("Graph labels must come from the original training split")
    products = torch.from_numpy(np.array(products))
    with torch.inference_mode():
        item_messages = torch.cat([F.normalize(products[block].mean(1), dim=1)
                                   for block in neighbors.split(config["graph_batch_size"])])
    return config, report, catalog, rows, [products, item_messages], reviews, ids, gold, split, tree, head, neighbor_labels


def cached_candidates(reference, gold):
    with np.load(reference / "candidates.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["query_indices"], np.arange(len(gold))):
            raise ValueError("Expected every labeled query in source order")
        candidates, base, targets = (archive[name] for name in ("candidates", "base", "targets"))
    found = candidates == gold[:, None]
    np.testing.assert_array_equal(targets, np.where(found.any(1), found.argmax(1), -1))
    return candidates, base, targets


def ranking_data(config, report, candidates, base, reviews, tree, head, neighbor_labels, targets=None):
    ids = torch.from_numpy(candidates)
    reviews = torch.from_numpy(np.array(reviews))
    probabilities = category_probabilities(head, tree, reviews, config["graph_batch_size"])
    matches = category_matches(probabilities, neighbor_labels, ids, config["ranking"]["batch_size"])
    if not torch.isfinite(matches).all():
        raise FloatingPointError("Non-finite category matches")
    choice = report["selected_soft_prior"]
    prior = torch.from_numpy(base) + choice["weight"] * matches[..., [depth - 1 for depth in choice["depths"]]].mean(-1)
    data = {"candidates": ids, "prior": prior, "reviews": reviews, "matches": matches}
    if targets is not None:
        data["targets"] = torch.from_numpy(targets)
    return data


def restore_model(checkpoint, settings, features):
    model = CategoryGraphRanker(features[0].shape[-1], settings["hidden"], len(features) - 1)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
    return model.eval()


def compare_boundary(reference, output, settings, smoke=False):
    started = time.perf_counter()
    config = read_json(reference / "config.json")
    ranking = config["ranking"]
    torch.set_num_threads(ranking["threads"])
    torch.set_float32_matmul_precision("highest")
    config, report, catalog, rows, features, reviews, ids, gold, split, tree, head, labels = load_graph(reference)
    del catalog, rows, ids
    candidates, base, targets = cached_candidates(reference, gold)
    if smoke:
        ranking = {**ranking, "epochs": 1}
        limited = {name: values[:128] for name, values in split.items()}
        chosen = torch.cat(list(limited.values())).sort().values
        split = {name: torch.searchsorted(chosen, values) for name, values in limited.items()}
        candidates, base, targets, reviews = candidates[chosen], base[chosen], targets[chosen], reviews[chosen]
    data = ranking_data(config, report, candidates, base, reviews, tree, head, labels, targets)
    del candidates, base, targets, reviews, labels
    print("Verified cached pools and reconstructed the original graph features", flush=True)

    control_path = reference / "product_gnn.pt"
    control = restore_model(control_path, ranking, features)
    rank_args = (ranking["batch_size"], ranking["temperature"])
    control_valid = predict(control, features, data, split["valid"], *rank_args)
    control_outer = predict(control, features, data, split["test"], *rank_args)
    with np.load(reference / "ranks.npz", allow_pickle=False) as previous:
        np.testing.assert_array_equal(control_valid, previous["inner_product_gnn"][:len(control_valid)])
        np.testing.assert_array_equal(control_outer, previous["outer_product_gnn"][:len(control_outer)])
        baseline_outer = previous["outer_baseline"][:len(control_outer)]
    print("Replayed every control rank for the selected validation and outer queries", flush=True)
    results = {"control_ce": {"boundary_weight": 0., "best_epoch": report["training"]["product_gnn"]["best_epoch"],
                               "inner": rank_metrics(control_valid, max_cutoff=10),
                               "outer": rank_metrics(control_outer, max_cutoff=10)}}
    predictions = {"control_ce": control_outer, "hybrid_80_20": baseline_outer}
    for weight in settings["weights"]:
        name = f"boundary_{weight:g}"
        variant = {**ranking, "boundary_weight": weight, "boundary_cutoff": settings["cutoff"]}
        valid, outer, trained = fit_ranker(name, features, data, split, variant, config["seed"], output)
        results[name] = {"boundary_weight": weight, **trained, "inner": rank_metrics(valid, max_cutoff=10),
                         "outer": rank_metrics(outer, max_cutoff=10)}
        predictions[name] = outer
    selected = max(results, key=lambda name: (results[name]["inner"]["hits@10"],
                                               results[name]["inner"]["mrr@10"], -results[name]["boundary_weight"]))
    recipe = {**ranking, "boundary_weight": results[selected]["boundary_weight"],
              "boundary_cutoff": settings["cutoff"], "epochs": results[selected]["best_epoch"]}
    enlarged = None
    if not smoke:
        if recipe["epochs"] < 1:
            raise ValueError("The selected recipe has no learned residual")
        enlarged_train = torch.cat((split["train"], split["valid"]))
        _, _, enlarged = fit_ranker("refit_16000", features, data, {"train": enlarged_train}, recipe, config["seed"], output)
        model = restore_model(output / "refit_16000.pt", recipe, features)
        ranks = predict(model, features, data, split["test"], *rank_args)
        enlarged.update({"outer": rank_metrics(ranks, max_cutoff=10),
                         "paired_vs_selected_14400": paired_comparison(ranks, predictions[selected], config["seed"], 10000)})
        predictions["refit_16000"] = ranks
    np.savez_compressed(output / "outer_ranks.npz", **predictions)
    result = {"status": "complete", "smoke": smoke, "selected_on_inner": selected, "fixed_recipe": recipe,
              "scope": "Same LoRA fold and 200 candidates. Original graph anchors and LoRA weights are fixed. The outer fold has been used in earlier development analyses.",
              "reference_run": reference.name, "reference_summary_sha256": file_sha256(reference / "summary.json"),
              "variants": results, "refit_16000": enlarged,
              "paired_vs_control": {name: paired_comparison(values, control_outer, config["seed"], 10000)
                                    for name, values in predictions.items()},
              "paired_vs_hybrid": {name: paired_comparison(values, baseline_outer, config["seed"], 10000)
                                   for name, values in predictions.items()},
              "seconds": time.perf_counter() - started,
              "artifact_sha256": {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()}}
    write_json(output / "summary.json", result)
    return result
