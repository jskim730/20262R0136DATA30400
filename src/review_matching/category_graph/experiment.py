"""Compare category score bonuses and graph residuals on one fixed LoRA fold."""

import re
import shutil
import time

import numpy as np
import torch

from ..bm25 import BM25Config, BM25Index, deterministic_top_k, review_query
from ..data_contract import current_data_identity
from ..dense import paired_comparison, rank_metrics, validate_vectors
from ..dense_experiment import check_hashes, read_json, resolve, write_json
from ..dense_topm import topm_scores
from ..encoder_data import file_sha256
from ..lora_model import CategoryTree, ConditionalCategoryHead
from ..ltr_data import load_embeddings
from ..paths import PROJECT_ROOT, project_path
from .model import candidate_ranks, category_matches, category_probabilities, fit_ranker, product_messages


def minmax(scores):
    low = scores.min()
    scale = scores.max() - low
    return (scores - low) / scale if scale > 0 else np.zeros_like(scores)


@torch.inference_mode()
def fusion_scores(index, rows, products, reviews, means, config):
    """Yield each exact full-catalog hybrid score row in source order."""
    products_t = products.T
    lexical_weight = config["bm25_weight"]
    started = time.perf_counter()
    for start in range(0, len(rows), config["score_batch_size"]):
        end = min(start + config["score_batch_size"], len(rows))
        inputs = torch.cat((reviews[start:end], means[start:end, None, :]), dim=1)
        # The sixth vector preserves the reference scorer's GEMM layout.
        cosine = (inputs.flatten(0, 1) @ products_t).reshape(end - start, 6, -1)[:, :5]
        dense = topm_scores(cosine, [3])["top3"].numpy().astype(np.float64)
        for q, dense_scores in zip(range(start, end), dense):
            row = rows[q]
            lexical, _ = index.score(review_query(row, index.config.review_separator),
                                     [review["text"] for review in row["reviews"]])
            fused = (1 - lexical_weight) * minmax(dense_scores) + lexical_weight * minmax(lexical)
            yield q, fused
        if end % 1024 == 0 or end == len(rows):
            print(f"Candidates {end}/{len(rows)}, {time.perf_counter() - started:.1f}s", flush=True)


def build_candidates(index, rows, products, reviews, means, gold, config):
    count = config["candidate_depth"]
    candidates = np.empty((len(rows), count), dtype=np.int32)
    base = np.empty(candidates.shape, dtype=np.float64)
    for q, fused in fusion_scores(index, rows, products, reviews, means, config):
        ids = deterministic_top_k(fused, count)
        candidates[q] = ids
        base[q] = fused[ids]
    if gold is None:
        return candidates, base, None
    matches = candidates == gold[:, None]
    targets = np.where(matches.any(1), matches.argmax(1), -1)
    return candidates, base, targets


def select_category_prior(data, split, settings):
    options = []
    for depths in settings["category_depths"]:
        # Use one-based depth in the config to match the course taxonomy.
        match = data["matches"][..., [depth - 1 for depth in depths]].mean(-1)
        for weight in settings["category_weights"]:
            prior = data["base"] + weight * match
            valid = split["valid"]
            ranks = candidate_ranks(prior[valid], data["candidates"][valid], data["targets"][valid])
            metrics = rank_metrics(ranks, max_cutoff=10)
            options.append({"depths": depths, "weight": weight, "valid": metrics})
    selected = max(options, key=lambda option: (option["valid"]["hits@10"], -option["weight"],
                                                option["valid"]["mrr@10"]))
    match = data["matches"][..., [depth - 1 for depth in selected["depths"]]].mean(-1)
    return data["base"] + selected["weight"] * match, selected, options


def run_category_graph(config, run_id, smoke=False):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    ranking = dict(config["ranking"])
    if smoke:
        ranking["epochs"] = 1
    torch.set_num_threads(ranking["threads"])
    torch.set_float32_matmul_precision("highest")
    started = time.perf_counter()
    output = project_path("runs_dir") / run_id
    output.mkdir(parents=True, exist_ok=False)

    encoder = resolve(config["encoder_run"])
    lora = resolve(config["lora_run"])
    selection = resolve(config["fusion_evaluation"])
    baseline_receipt = read_json(selection / "summary.json")
    if baseline_receipt["status"] != "complete" or baseline_receipt["best_by_selection_split"]["all_20000"] != f"score_minmax_w{config['bm25_weight']:g}":
        raise ValueError("Expected the selected Min-Max baseline")
    check_hashes(PROJECT_ROOT, baseline_receipt["source_sha256"])
    catalog, rows, products, reviews, ids, _ = load_embeddings(config, "train_gold")
    export = read_json(encoder / "summary.json")
    identity = current_data_identity(verify_files=True)
    if export["input_data"] != identity or export["training_run"] != lora.name:
        raise ValueError("Encoder does not match the selected LoRA run and processed data")
    artifact_hashes = read_json(lora / "artifacts.json")["artifact_sha256"]
    check_hashes(lora, {name: artifact_hashes[name] for name in ("best.pt", "category_head.pt", "splits.json", "config.json")})
    if export["adapter_best_sha256"] != artifact_hashes["best.pt"]:
        raise ValueError("Category head and vectors come from different checkpoints")
    manifest = read_json(encoder / config["encoder_manifest"])["artifact_sha256"]
    check_hashes(encoder, {"train_gold/queries.npy": manifest["train_gold/queries.npy"]})
    means = np.load(encoder / "train_gold/queries.npy", mmap_mode="r", allow_pickle=False)
    validate_vectors(means, (len(rows), products.shape[1]))
    split_original = read_json(lora / "splits.json")
    if not np.array_equal(np.sort(np.concatenate(list(split_original.values()))), np.arange(len(rows))):
        raise ValueError("Expected disjoint train, validation, and outer coverage")
    positions = {item: i for i, item in enumerate(ids)}
    gold = np.array([positions[row["item_id"]] for row in rows])
    if len(np.unique(gold)) != len(gold):
        raise ValueError("Expected unique gold products across the supplied splits")
    train_indices = np.asarray(split_original["train"])
    taxonomy_path = project_path("raw_data_dir") / "category_taxonomy.txt"
    tree = CategoryTree.from_text(taxonomy_path.read_text(encoding="utf-8-sig"))
    labels = tree.labels([rows[q]["category_path"] for q in train_indices])
    anchor_ids = torch.from_numpy(gold[train_indices])
    sources = {"input_data": identity, "baseline_receipt_sha256": file_sha256(selection / "summary.json"),
               "encoder_manifest_sha256": file_sha256(encoder / config["encoder_manifest"]),
               "lora_artifact_sha256": {k: artifact_hashes[k] for k in ("best.pt", "category_head.pt", "splits.json")},
               "bm25_config_sha256": file_sha256(resolve(config["bm25_config"])),
               "source_code_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in
                                      ("src/review_matching/category_graph/__init__.py", "src/review_matching/category_graph/model.py",
                                       "src/review_matching/category_graph/experiment.py", "scripts/category_graph.py")}}
    for name in sources["source_code_sha256"]:
        snapshot = output / "code" / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / name, snapshot)
    write_json(output / "config.json", config)
    write_json(output / "sources.json", sources)

    limits = {"train": 128, "valid": 64, "test": 64}
    selected = {name: np.array(indices[:limits[name]] if smoke else indices)
                for name, indices in split_original.items()}
    row_ids = np.sort(np.concatenate(list(selected.values())))
    split = {name: torch.from_numpy(np.searchsorted(row_ids, indices)) for name, indices in selected.items()}
    rows = [rows[q] for q in row_ids]
    reviews = torch.from_numpy(reviews[row_ids].copy())
    means = torch.from_numpy(means[row_ids].copy())
    products = torch.from_numpy(np.array(products))
    bm25_config = BM25Config.load(resolve(config["bm25_config"]))
    reference_bm25 = read_json(resolve(config["bm25_reference"]) / "summary.json")["config"]
    reference_bm25["product_fields"] = tuple(reference_bm25["product_fields"])
    if bm25_config != BM25Config(**reference_bm25):
        raise ValueError("Expected the unchanged BM25 scoring configuration")
    bm25 = BM25Index(catalog, bm25_config)
    del catalog
    print(f"Verified artifacts and split; building fixed Top-{config['candidate_depth']} pools", flush=True)
    candidates, base, targets = build_candidates(bm25, rows, products, reviews, means, gold[row_ids], config)
    del rows, means, bm25
    data = {"candidates": torch.from_numpy(candidates), "base": torch.from_numpy(base),
            "targets": torch.from_numpy(targets), "reviews": reviews}
    base_ranks = candidate_ranks(data["base"], data["candidates"], data["targets"])
    with np.load(selection / "ranks_at_10.npz", allow_pickle=False) as reference:
        name = f"score_minmax_w{config['bm25_weight']:g}"
        expected = reference["ranks"][reference["methods"].tolist().index(name), row_ids]
    np.testing.assert_array_equal(np.minimum(base_ranks, 11), expected)
    np.savez_compressed(output / "candidates.npz", candidates=candidates, base=base,
                        targets=targets, query_indices=row_ids)
    print("Baseline ranks replayed exactly; constructing train-anchored product and taxonomy messages", flush=True)

    settings = read_json(lora / "config.json")["category"]
    head = ConditionalCategoryHead(products.shape[1], tree, settings["hidden_dim"], settings["dropout"], settings["level_weights"])
    head.load_state_dict(torch.load(lora / "category_head.pt", map_location="cpu", weights_only=True))
    probabilities = category_probabilities(head.eval(), tree, reviews, config["graph_batch_size"])
    neighbors, neighbor_labels, item_messages, path_messages = product_messages(
        products, anchor_ids, labels, tree, config["neighbors"], config["graph_batch_size"])
    if (neighbors == torch.arange(len(products))[:, None]).any() or not np.isin(neighbors.numpy(), anchor_ids.numpy()).all():
        raise ValueError("Graph must use only other training anchors")
    np.save(output / "product_neighbors.npy", neighbors.numpy(), allow_pickle=False)
    data["matches"] = category_matches(probabilities, neighbor_labels, data["candidates"], ranking["batch_size"])
    if not torch.isfinite(data["matches"]).all():
        raise FloatingPointError("Invalid category match scores")
    del probabilities, neighbor_labels
    data["prior"], soft_choice, soft_sweep = select_category_prior(data, split, config)
    print("Category prior selected on inner validation", soft_choice, flush=True)
    soft_ranks = candidate_ranks(data["prior"], data["candidates"], data["targets"])
    valid, outer = split["valid"], split["test"]
    ranks = {"baseline": (base_ranks[valid], base_ranks[outer]),
             "soft_category": (soft_ranks[valid], soft_ranks[outer])}
    controls = {"self_only": [products], "product_gnn": [products, item_messages],
                "category_gnn": [products, item_messages, path_messages]}
    training = {}
    for name, features in controls.items():
        valid_ranks, outer_ranks, training[name] = fit_ranker(name, features, data, split, ranking, config["seed"], output)
        ranks[name] = (valid_ranks, outer_ranks)
    metrics = {name: {"inner": rank_metrics(inner, max_cutoff=10), "outer": rank_metrics(test, max_cutoff=10)}
               for name, (inner, test) in ranks.items()}
    compare = {f"{name}_vs_{reference}": paired_comparison(ranks[name][1], ranks[reference][1], config["seed"], 10000)
               for name, reference in (("soft_category", "baseline"), ("self_only", "soft_category"),
                                       ("product_gnn", "self_only"), ("category_gnn", "product_gnn"),
                                       ("category_gnn", "baseline"))}
    np.savez_compressed(output / "ranks.npz", inner_queries=selected["valid"], outer_queries=selected["test"],
                        **{f"{split_name}_{name}": values for name, pair in ranks.items()
                           for split_name, values in zip(("inner", "outer"), pair, strict=True)})
    result = {"status": "complete", "smoke": smoke, "device": "cpu", "torch": torch.__version__,
              "numpy": np.__version__, "split_sizes": {k: len(v) for k, v in split.items()},
              "anchor_count": len(anchor_ids), "category_depth_sizes": [len(x) for x in tree.levels],
              "candidate_depth": config["candidate_depth"],
              "candidate_coverage": {k: (data["targets"][v] >= 0).double().mean().item() for k, v in split.items()},
              "baseline_exact_replay_queries": len(base_ranks), "metrics": metrics,
              "selected_soft_prior": soft_choice, "soft_sweep": soft_sweep, "training": training,
              "outer_paired": compare, "seconds": time.perf_counter() - started,
              "scope": "One product-disjoint LoRA fold. Baseline 80:20 was previously selected using all development queries. The outer split is reused for development analysis.",
              "artifact_sha256": {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()}}
    write_json(output / "summary.json", result)
    return result
