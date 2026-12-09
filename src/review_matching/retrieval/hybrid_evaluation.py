"""Dev comparison of dense + BM25 fusion budgets on archived validation rankings, with LambdaMART."""

import io
import json
from pathlib import PurePosixPath

import numpy as np
import tarfile

from ..common.io import check_hashes, file_sha256, fingerprint, read_json, resolve, write_json
from ..data.split import stratified_split
from .hybrid import export_candidates, hybrid_candidates, rank_bm25


CUTOFFS = (10, 50, 100)


MISS = np.iinfo(np.int32).max


def archived_validation(path, sha256, evaluations, expected, data, query_rows):
    if file_sha256(path) != sha256:
        raise ValueError("Validation archive differs from the configured hash")
    required = {"inputs.json", "catalog_ids.json", "validation_query_ids.json", *evaluations}
    result, directories = {}, set()
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.name not in required:
                continue
            if name.name in result:
                raise ValueError(f"Duplicate archived member: {name.name}")
            directories.add(name.parent)
            with archive.extractfile(member) as stream:
                if name.suffix == ".json":
                    result[name.name] = json.load(stream)
                else:
                    with np.load(io.BytesIO(stream.read()), allow_pickle=False) as saved:
                        result[name.name] = dict(saved)
    if result.keys() != required or len(directories) != 1:
        raise ValueError("Expected one archived validation run")
    if (any(result["inputs.json"][key] != expected[key] for key in
            ("catalog_sha256", "queries_sha256", "split_sha256", "bm25_sha256"))
            or result["catalog_ids.json"] != data.catalog_ids
            or result["validation_query_ids.json"] != [data.train[i]["query_id"] for i in query_rows]):
        raise ValueError("Archived input provenance differs from the Stage 1 split")
    for name in evaluations:
        saved = result[name]
        rows, scores = saved["top_rows"], saved["top_scores"]
        if (saved["done"].item() != len(query_rows) or not np.array_equal(saved["query_rows"], query_rows)
                or rows.shape != scores.shape or len(rows) != len(query_rows)
                or np.any((rows < 0) | (rows >= len(data.catalog))) or not np.isfinite(scores).all()
                or np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0)):
            raise ValueError(f"Archived rankings differ from the validation catalog: {name}")
    return [result[name] for name in evaluations]


def candidate_gold_ranks(rows, gold):
    matches = rows == gold[:, None]
    return np.where(matches.any(axis=1), matches.argmax(axis=1) + 1, MISS)


def quota_candidates(primary, secondary, depth, reserve):
    ranked = []
    for first, other in zip(primary, secondary):
        kept = first[:depth - reserve]
        added = other[(other >= 0) & ~np.isin(other, kept)][:reserve]
        selected = np.r_[kept, added]
        if len(selected) < depth:
            selected = np.r_[selected, first[~np.isin(first, selected)][:depth - len(selected)]]
        ranked.append(selected)
    return np.asarray(ranked, dtype=np.int32)


def score_features(sources, i, popularity, *, popularity_scale=1.0, candidates=None):
    ids = np.unique(np.concatenate([rows[i] for rows, _ in sources]))
    if candidates is not None:
        ids = np.union1d(ids, candidates)
    columns, counts = [], []
    for (rows, scores), pop in zip(sources, popularity):
        positions = np.searchsorted(ids, rows[i])
        rank = np.zeros(len(ids), dtype=np.float32)
        rank[positions] = np.arange(1, len(positions) + 1)
        value = np.full(len(ids), np.nan, dtype=np.float32)
        value[positions] = scores[i]
        norm = np.zeros(len(ids), dtype=np.float32)
        lo, hi = scores[i].min(), scores[i].max()
        if hi > lo:
            norm[positions] = (scores[i] - lo) / (hi - lo)
        columns.extend((rank, value, norm))
        # Count other queries where the product reaches this source's Top-100.
        other_count = pop[ids] - ((rank > 0) & (rank <= 100))
        counts.append(np.log1p(other_count * popularity_scale))
    values = np.column_stack(columns + counts).astype(np.float32)
    if candidates is not None:
        return candidates, values[np.searchsorted(ids, candidates)]
    return ids, values


def lambdamart_scores(features, labels, columns, params, options):
    """Predict each query's candidates with a model trained on the other folds."""
    import lightgbm as lgb

    order = np.random.default_rng(options["seed"]).permutation(len(labels))
    folds = np.array_split(order, options["folds"])
    covered = np.asarray([y.any() for y in labels])
    predictions = [None] * len(labels)
    for fold in folds:
        train = np.flatnonzero(covered & ~np.isin(np.arange(len(labels)), fold))
        dataset = lgb.Dataset(np.concatenate([features[i][:, columns] for i in train]),
                              label=np.concatenate([labels[i] for i in train]),
                              group=[len(labels[i]) for i in train])
        model = lgb.train(params, dataset, num_boost_round=options["rounds"])
        scores = model.predict(np.concatenate([features[i][:, columns] for i in fold]),
                               num_threads=params["num_threads"])
        starts = np.cumsum([len(labels[i]) for i in fold])[:-1]
        for i, values in zip(fold, np.split(scores, starts)):
            predictions[i] = values
    return predictions


def lambdamart_ranks(features, labels, columns, params, options):
    predictions = lambdamart_scores(features, labels, columns, params, options)
    ranks = np.full(len(labels), MISS, dtype=np.int32)
    for i, (values, target) in enumerate(zip(predictions, labels)):
        found = np.flatnonzero(target)
        if len(found):
            j = found[0]
            # Features are in catalog order; ties match the deterministic retriever.
            ranks[i] = 1 + np.count_nonzero(values > values[j]) + np.count_nonzero(values[:j] == values[j])
    return ranks


def compare_scores(dense, epoch8, stage2, lexical, gold, catalog_size, options, cpu_threads, with_ltr):
    sources = (dense, epoch8, stage2, lexical)
    weights = {
        "rrf_three_checkpoints_c20": (20, [.55, .15, .10, .20]),
        "rrf_three_checkpoints_c60": (60, [.55, .15, .10, .20]),
        "minmax_epoch5": (None, [.8, 0, 0, .2]),
        "minmax_three_checkpoints": (None, [.55, .15, .10, .20]),
    }
    result = {name: np.full(len(gold), MISS, dtype=np.int32) for name in weights}
    popularity = [np.bincount(rows[:, :100].ravel(), minlength=catalog_size) for rows, _ in sources]
    features, labels, two_source_features, two_source_labels = [], [], [], []
    for i, target in enumerate(gold):
        ids, values = score_features(sources, i, popularity)
        target_indices = np.flatnonzero(ids == target)
        if len(target_indices):
            j = target_indices[0]
            for name, (constant, source_weights) in weights.items():
                ranks = values[:, :12:3]
                scores = (np.where(ranks > 0, 1 / (constant + ranks), 0) if constant is not None
                          else values[:, 2:12:3]) @ source_weights
                result[name][i] = (1 + np.count_nonzero(scores > scores[j])
                                   + np.count_nonzero(scores[:j] == scores[j]))
        if with_ltr:
            features.append(values)
            labels.append((ids == target).astype(np.int8))
            present = (values[:, 0] > 0) | (values[:, 9] > 0)
            two_source_features.append(values[present][:, [0, 1, 2, 9, 10, 11]])
            two_source_labels.append(labels[-1][present])
    if with_ltr:
        params = lambda_parameters({**options, "cpu_threads": cpu_threads}, options["seed"])
        result["lambda_epoch5"] = lambdamart_ranks(two_source_features, two_source_labels,
                                                  slice(None), params, options)
        result["lambda_three_checkpoints"] = lambdamart_ranks(features, labels, slice(12), params, options)
        result["lambda_three_checkpoints_hub"] = lambdamart_ranks(features, labels, slice(None), params, options)
    return result


LABELS = {
    "bm25": "BM25",
    "epoch5_dense": "Stage 1 epoch 5 MaxSim",
    "epoch8_dense": "Stage 1 epoch 8 MaxSim",
    "stage2_final_dense": "Stage 2 epoch 4 MaxSim",
    "hybrid_default": "Default hybrid (epoch 5 + BM25, RRF)",
    "rrf_epoch5_bm25_100_c20": "Epoch 5 + BM25 Top-100 RRF (c=20)",
    "rrf_epoch5_bm25_100_c60": "Epoch 5 + BM25 Top-100 RRF (c=60)",
    "rrf_epoch5_bm25_500_w03": "Epoch 5 + BM25 Top-500 RRF (BM25 weight=0.30)",
    "stage2_best_hybrid": "Stage 2 mid-epoch 1 + BM25 (best earlier R@200)",
    "stage2_final_hybrid": "Stage 2 epoch 4 + BM25",
    "hybrid_90_stage2_10": "Default hybrid 90 + 10 new from Stage 2 hybrid",
    "hybrid_80_stage2_20": "Default hybrid 80 + 20 new from Stage 2 hybrid",
    "dense_80_bm25_20": "Epoch 5 MaxSim 80 + 20 new from BM25",
    "rrf_three_checkpoints_c20": "Three MaxSim checkpoints + BM25 RRF (c=20)",
    "rrf_three_checkpoints_c60": "Three MaxSim checkpoints + BM25 RRF (c=60)",
    "minmax_epoch5": "Epoch 5 + BM25 min-max score fusion",
    "minmax_three_checkpoints": "Three MaxSim checkpoints + BM25 min-max score fusion",
    "lambda_epoch5": "Epoch 5 + BM25 LambdaMART",
    "lambda_three_checkpoints": "Three MaxSim checkpoints + BM25 LambdaMART",
    "lambda_three_checkpoints_hub": "Three MaxSim checkpoints + BM25 LambdaMART (with product hub counts)",
}


def evaluate(config, submission, stage1, expected, data, output, identity, args):
    paths = [row["category_path"] for row in data.train]
    stage1_path = resolve(submission["stage1_archive"])
    split = stratified_split(data.taxonomy.leaf_ids(paths), stage1["validation_count"], stage1["seed"])
    if fingerprint(split) != expected["split_sha256"]:
        raise ValueError("Evaluation split differs from the trained checkpoint")
    query_rows = np.array(split["valid"])
    queries = [data.train[i] for i in query_rows]
    query_ids = [row["query_id"] for row in queries]
    catalog_rows = {key: i for i, key in enumerate(data.catalog_ids)}
    gold = np.asarray([catalog_rows[row["item_id"]] for row in queries])
    options = config["evaluation"]
    stage2_names = ["validation_initial.npz", options["stage2_best_after_training"], options["stage2_final_saved"]]
    epoch5, stage2_best, stage2 = archived_validation(resolve(options["stage2_archive"]),
        options["stage2_archive_sha256"], stage2_names, expected, data, query_rows)
    (epoch8,) = archived_validation(stage1_path, submission["stage1_archive_sha256"],
                                    ["validation_08.npz"], expected, data, query_rows)
    for saved in (epoch5, epoch8, stage2_best, stage2):
        rows = saved["top_rows"]
        np.testing.assert_array_equal(candidate_gold_ranks(rows, gold),
                                      np.where(saved["gold_ranks"] <= rows.shape[1], saved["gold_ranks"], MISS))

    fusion = config["fusion"]
    depth = config["candidate_depth"]
    if fusion["dense_depth"] > epoch5["top_rows"].shape[1]:
        raise ValueError("Configured dense depth exceeds the saved validation ranks")
    lexical, lexical_scores = rank_bm25(data.catalog, queries, config["bm25_policy"],
                                       max(500, fusion["bm25_depth"]), output / "bm25_ranks.npz", identity)
    bm_folder = resolve(stage1["bm25_run"])
    check_hashes(bm_folder, expected["bm25_sha256"])
    dense = epoch5["top_rows"]
    initial_rrf = hybrid_candidates(dense, lexical[:, :500], 100, 20, .2)
    best_rrf = hybrid_candidates(stage2_best["top_rows"], lexical[:, :500], 100, 20, .2)
    final_rrf = hybrid_candidates(stage2["top_rows"], lexical[:, :500], 100, 20, .2)
    if read_json(bm_folder / "summary.json")["config"] == config["bm25_policy"]:
        bm_reference = np.load(bm_folder / "train_gold/top_indices.npy", allow_pickle=False)
        np.testing.assert_array_equal(lexical[:, :bm_reference.shape[1]], bm_reference[query_rows])
        for ranked, saved in ((initial_rrf, epoch5), (best_rrf, stage2_best), (final_rrf, stage2)):
            np.testing.assert_array_equal(ranked, saved["hybrid_rows"][:, :100])
    default = hybrid_candidates(dense[:, :fusion["dense_depth"]], lexical[:, :fusion["bm25_depth"]],
                                depth, fusion["constant"], fusion["bm25_weight"])
    baseline = {
        "bm25": candidate_gold_ranks(lexical, gold),
        "epoch5_dense": epoch5["gold_ranks"], "epoch8_dense": epoch8["gold_ranks"],
        "stage2_final_dense": stage2["gold_ranks"],
        "hybrid_default": candidate_gold_ranks(default, gold),
        "rrf_epoch5_bm25_100_c20": candidate_gold_ranks(hybrid_candidates(dense, lexical[:, :100], 100, 20, .2), gold),
        "rrf_epoch5_bm25_100_c60": candidate_gold_ranks(hybrid_candidates(dense, lexical[:, :100], 100, 60, .2), gold),
        "rrf_epoch5_bm25_500_w03": candidate_gold_ranks(hybrid_candidates(dense, lexical[:, :500], 100, 20, .3), gold),
        "stage2_best_hybrid": candidate_gold_ranks(best_rrf, gold),
        "stage2_final_hybrid": candidate_gold_ranks(final_rrf, gold),
        "hybrid_90_stage2_10": candidate_gold_ranks(quota_candidates(initial_rrf, final_rrf, 100, 10), gold),
        "hybrid_80_stage2_20": candidate_gold_ranks(quota_candidates(initial_rrf, final_rrf, 100, 20), gold),
        "dense_80_bm25_20": candidate_gold_ranks(quota_candidates(dense, lexical[:, :100], 100, 20), gold),
    }
    hashes = export_candidates(output, default, query_ids, data.catalog_ids)
    baseline.update(compare_scores(
        (dense, epoch5["top_scores"]), (epoch8["top_rows"], epoch8["top_scores"]),
        (stage2["top_rows"], stage2["top_scores"]), (lexical[:, :100], lexical_scores[:, :100]),
        gold, len(data.catalog), options["lambdamart"], args.cpu_threads, args.with_lambdamart))
    metrics = {name: {f"recall@{k}": float(np.mean(ranks <= k)) for k in CUTOFFS}
               for name, ranks in baseline.items()}
    write_json(output / "metrics.json", metrics)
    report = [
        "# Contriever hybrid candidate comparison", "",
        f"Candidate recall on {len(queries):,} validation queries over {len(data.catalog):,} products.", "",
        "| Method | Recall@10 | Recall@50 | Recall@100 |",
        "|---|---:|---:|---:|",
    ]
    report.extend(f"| {LABELS[name]} | " + " | ".join(f"{row[f'recall@{k}']:.2%}" for k in CUTOFFS) + " |"
                  for name, row in metrics.items())
    report.extend([
        "", "The three checkpoints are Stage 1 epochs 5 and 8 and Stage 2 epoch 4. "
        "Multi-checkpoint and score fusion use the saved MaxSim rankings and the BM25 Top-100.",
        "LambdaMART is trained and evaluated with query-level 5-fold cross-validation on the same development set.",
        "Stage 2 is compared up to the validation point saved in the local archive. "
        "These numbers precede the cross-encoder and come from a repeatedly used development set.",
    ] if args.with_lambdamart else [
        "", "The three checkpoints are Stage 1 epochs 5 and 8 and Stage 2 epoch 4.",
        "These numbers precede the cross-encoder and come from a repeatedly used development set.",
    ])
    (output / "comparison.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"queries": len(queries), "catalog": len(data.catalog), "candidates_per_query": depth,
            "artifact_sha256": hashes, "metrics_file": "metrics.json", "comparison_file": "comparison.md"}


def lambda_parameters(config, seed):
    return {"objective": "lambdarank", "metric": "None", "label_gain": [0, 1],
            "lambdarank_truncation_level": config["truncation_level"],
            "learning_rate": config["learning_rate"], "num_leaves": config["num_leaves"],
            "min_data_in_leaf": config["min_data_in_leaf"], "lambda_l2": config["lambda_l2"],
            "max_bin": config["max_bin"], "feature_fraction": config["feature_fraction"],
            "seed": seed, "feature_fraction_seed": seed, "data_random_seed": seed,
            "deterministic": True, "force_col_wise": True, "num_threads": config["cpu_threads"],
            "device_type": "cpu", "verbosity": -1}
