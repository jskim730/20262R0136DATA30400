"""Evaluate review memory and column normalization on archived hybrid candidates."""

import argparse
from itertools import product

import numpy as np
import torch

from .category_hierarchy import stratified_split
from .contriever_hybrid import hybrid_candidates
from .contriever_hybrid_evaluation import (
    CUTOFFS, archived_validation, candidate_gold_ranks, lambdamart_scores, score_features,
)
from .contriever_maxsim_data import fingerprint
from .contriever_submission import load_contriever_data, load_stage1
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256
from .lora_training import run_directory
from .ltr_lambdamart import lambda_parameters
from .maxsim_experiment import atomic_npz
from .review_memory import fit_tfidf, load_memory_config, nearest_rows, review_bags, verify_originals


def normalized_columns(rows, scores, catalog_size, temperature, strength, method):
    """Apply a product penalty using the saved Top-K from every query, including itself."""
    if temperature <= 0 or strength < 0 or method not in {"observed", "cutoff"}:
        raise ValueError("Invalid column normalization settings")
    scaled = scores.astype(np.float64) / temperature
    shift = scaled.max()
    weights = np.exp(scaled - shift)
    if method == "observed":
        totals = np.bincount(rows.ravel(), weights=weights.ravel(), minlength=catalog_size)
    else:
        # Every omitted score is bounded above by that query's last retained score.
        cutoff = weights.min(axis=1, keepdims=True)
        totals = cutoff.sum() + np.bincount(
            rows.ravel(), weights=(weights - cutoff).ravel(), minlength=catalog_size)
    return scaled - strength * (shift + np.log(totals[rows]))


def reorder(rows, scores):
    order = np.lexsort((rows, -scores), axis=1)
    return np.take_along_axis(rows, order, axis=1)


def column_rrf(dense, lexical, gold, catalog_size, fusion, options, folds):
    trials, trial_settings = {method: [] for method in options["methods"]}, {}
    for method, temperature, strength in product(options["methods"], options["temperatures"],
                                                 options["strengths"]):
        rows, scores = dense
        adjusted = normalized_columns(rows, scores, catalog_size, temperature, strength, method)
        ranked = hybrid_candidates(reorder(rows, adjusted), lexical, 100,
                                   fusion["constant"], fusion["bm25_weight"])
        key = f"{method}_T{temperature:g}_beta{strength:g}"
        trials[method].append((key, ranked, candidate_gold_ranks(ranked, gold)))
        trial_settings[key] = {"type": method, "temperature": temperature, "strength": strength}

    picked, grid = {}, {}
    for method, candidates in trials.items():
        combined = np.empty_like(candidates[0][1])
        selected = []
        for fold in folds:
            train = ~np.isin(np.arange(len(gold)), fold)
            choice = max(candidates, key=lambda trial: tuple(
                np.count_nonzero(trial[2][train] <= k) for k in reversed(CUTOFFS)))
            selected.append(choice[0])
            combined[fold] = choice[1][fold]
        picked[method] = {"rows": combined, "fold_choices": selected}
        for key, _, ranks in candidates:
            grid[key] = {**trial_settings[key], **measure(ranks)}
    return picked, grid


def ltr_candidates(sources, gold, catalog_size, options, column, threads):
    params = lambda_parameters({**options, "cpu_threads": threads}, options["seed"])
    popularity = [np.bincount(rows[:, :100].ravel(), minlength=catalog_size) for rows, _ in sources]
    adjusted = [normalized_columns(rows, scores, catalog_size, column["ltr_temperature"],
                                   column["ltr_strength"], "observed") for rows, scores in sources[:3]]
    ids, features, labels = [], [], []
    for i, target in enumerate(gold):
        candidates, base = score_features(sources, i, popularity)
        extra = []
        for (source_rows, _), corrected in zip(sources[:3], adjusted):
            positions = np.searchsorted(candidates, source_rows[i])
            values = np.full(len(candidates), np.nan, dtype=np.float32)
            ranks = np.zeros(len(candidates), dtype=np.float32)
            values[positions] = corrected[i]
            order = np.lexsort((source_rows[i], -corrected[i]))
            ranks[positions[order]] = np.arange(1, len(positions) + 1)
            extra.extend((values, ranks))
        ids.append(candidates)
        features.append(np.column_stack([base, *extra]).astype(np.float32, copy=False))
        labels.append((candidates == target).astype(np.int8))
    result = {}
    for name, columns in (("ltr", slice(16)), ("ltr_column", slice(None))):
        print(f"Running out-of-fold {name}", flush=True)
        predictions = lambdamart_scores(features, labels, columns, params, options)
        result[name] = np.stack([rows[np.lexsort((rows, -scores))[:100]]
                                 for rows, scores in zip(ids, predictions)])
    return result


def memory_signals(train, valid, lookup, options, settings):
    """Return real 5v5 neighbors and paired 3v2 overlap/no-overlap controls."""
    rng = np.random.default_rng(options["seed"])
    cutoff = options["query_reviews"]
    n_simulated = round(len(valid) * options["simulated_overlap"])
    planted = np.sort(rng.choice(len(valid), n_simulated, replace=False))
    left, right = [], []
    for row in valid:
        order = rng.permutation(len(row["reviews"]))
        left.append({"reviews": [row["reviews"][i] for i in order[:cutoff]]})
        right.append({"reviews": [row["reviews"][i] for i in order[cutoff:]]})

    def bags(rows):
        return review_bags(rows, settings["token_pattern"])

    def tfidf(rows):
        matrix, _ = fit_tfidf(rows, settings["min_df"], settings["max_df_fraction"])
        return matrix

    def predict(q, docs, targets):
        sims, rows = nearest_rows(q, docs, 2, settings["chunk"])
        return np.asarray(targets)[rows[:, 0]], sims[:, 0], sims[:, 0] - sims[:, 1]

    train_bags = bags(train)
    labels = [lookup[row["item_id"]] for row in train]
    n = len(labels)
    matrix = tfidf(train_bags + bags(valid))
    real = predict(matrix[n:], matrix[:n], labels)
    matrix = tfidf(train_bags + bags([right[i] for i in planted]) + bags(left))
    query = matrix[n + n_simulated:]
    control = predict(query, matrix[:n], labels)
    simulated = predict(query, matrix[:n + n_simulated],
                        labels + [lookup[valid[i]["item_id"]] for i in planted])
    return {"real": real, "paired_control": control, "simulated": simulated}, planted


def insert_memory(ranked, candidates, eligible, slot):
    """Move or add one memory candidate at a fixed slot while preserving the budget."""
    result = ranked.copy()
    for i in np.flatnonzero(eligible):
        item = candidates[i]
        row = ranked[i]
        if np.any(row[:slot] == item):
            continue
        rest = row[slot - 1:]
        result[i, slot - 1] = item
        result[i, slot:] = rest[rest != item][:ranked.shape[1] - slot]
    return result


def measure(ranks):
    return {f"recall@{k}": float(np.mean(ranks <= k)) for k in CUTOFFS}


def assess(ranked, gold, baseline=None):
    ranks = candidate_gold_ranks(ranked, gold)
    result = measure(ranks)
    if baseline is not None:
        reference = candidate_gold_ranks(baseline, gold)
        result["paired_hits"] = {str(k): {
            "gained": int(np.count_nonzero((reference > k) & (ranks <= k))),
            "lost": int(np.count_nonzero((reference <= k) & (ranks > k))),
        } for k in CUTOFFS}
    return result


def run_memory(bases, signals, gold, options):
    by_scenario = {}
    for scenario, (items, sim, margin) in signals.items():
        gated = (sim >= options["min_similarity"]) & (margin >= options["min_margin"])
        result = {}
        for base_name, base in bases.items():
            result[base_name] = {}
            for name, slot, mask in (("slot10_all", 10, np.ones(len(gold), dtype=bool)),
                                     ("slot10_gated", 10, gated), ("slot100_gated", 100, gated)):
                ranked = insert_memory(base, items, mask, slot)
                result[base_name][name] = {**assess(ranked, gold, base),
                                          "modified": int(np.any(ranked != base, axis=1).sum())}
        by_scenario[scenario] = {"nearest_gold": int(np.count_nonzero(items == gold)),
                                 "gated": int(gated.sum()),
                                 "gated_gold": int(np.count_nonzero((items == gold) & gated)),
                                 "results": result}
    return by_scenario


def write_report(output, norm, memory, n, planted, options):
    report = [
        "# Contriever hybrid · 열 정규화와 리뷰 기억", "",
        f"검증 쿼리 {n:,}개, 쿼리당 Top-100 후보. 모든 Recall은 cross-encoder 적용 전입니다.", "",
        "## 열 정규화", "",
        "| 방법 | Recall@10 | Recall@50 | Recall@100 |", "|---|---:|---:|---:|",
    ]

    def format_row(name, row):
        return f"| {name} | " + " | ".join(f"{row[f'recall@{k}']:.2%}" for k in CUTOFFS) + " |"

    for name, row in norm.items():
        report.append(format_row(name, row))
    report += [
        "", "MaxSim 저장 후보는 체크포인트별 Top-500·300·500입니다. "
        "observed는 저장 점수의 열별 log-sum-exp, cutoff는 누락 점수를 저장 컷오프로 근사합니다.",
        "RRF 열 정규화 설정은 다른 4개 fold에서 Recall@100·@50·@10 순으로 고릅니다. "
        "LambdaMART는 동일한 5-fold 평가에서 열 정규화 점수와 순위 특성을 추가했습니다.",
        "", "## 리뷰 기억", "",
        f"실제 조건은 학습 쿼리 18,000개만 bank에 씁니다. 모의 조건은 검증 {planted:,}개 상품에 "
        f"동일 상품의 다른 리뷰를 심은 {options['query_reviews']}대{5-options['query_reviews']} 비교이며 "
        "기준 hybrid는 원본 리뷰 5개의 저장 순위를 사용합니다. 쌍 대조군은 같은 조회 리뷰에서 이 항목들을 뺍니다.",
        "gated는 TF-IDF 코사인과 1·2위 격차 기준을 모두 만족한 경우입니다.", "",
        "| 조건 · 후보 · 방법 | Recall@10 | Recall@50 | Recall@100 |", "|---|---:|---:|---:|",
    ]
    for scenario, row in memory.items():
        for base, trials in row["results"].items():
            for method, metrics in trials.items():
                report.append(format_row(f"{scenario} · {base} · {method}", metrics))
    (output / "comparison.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/contriever_hybrid_signals.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    config = read_json(resolve(args.config))
    hybrid = read_json(resolve(config["hybrid_config"]))
    previous = resolve(config["validation_run"])
    receipt = read_json(previous / "summary.json")
    check_hashes(previous, receipt["artifact_sha256"])
    originals = verify_originals()
    submission = read_json(resolve(hybrid["submission_config"]))
    stage1, expected, catalog_ids, _ = load_stage1(submission)
    data = load_contriever_data(stage1, expected, catalog_ids)
    if receipt["inputs"] != data.hashes or receipt["config"]["fusion"] != hybrid["fusion"]:
        raise ValueError("Hybrid inputs differ from the saved comparison")
    split = stratified_split(data.taxonomy.leaf_ids([row["category_path"] for row in data.train]),
                             stage1["validation_count"], stage1["seed"])
    if fingerprint(split) != expected["split_sha256"]:
        raise ValueError("Validation split differs from the checkpoint")
    rows = np.asarray(split["valid"])
    valid = [data.train[i] for i in rows]
    train = [data.train[i] for i in split["train"]]
    if (read_json(previous / "query_ids.json") != [row["query_id"] for row in valid]
            or read_json(previous / "catalog_ids.json") != catalog_ids):
        raise ValueError("Saved hybrid candidates use a different query or catalog order")
    lookup = {key: i for i, key in enumerate(catalog_ids)}
    gold = np.asarray([lookup[row["item_id"]] for row in valid])
    if np.intersect1d(gold, [lookup[row["item_id"]] for row in train]).size:
        raise ValueError("Expected disjoint review memory products for the real evaluation")
    evaluation = hybrid["evaluation"]
    dense, stage2 = archived_validation(resolve(evaluation["stage2_archive"]), evaluation["stage2_archive_sha256"],
        ["validation_initial.npz", evaluation["stage2_final_saved"]], expected, data, rows)
    (epoch8,) = archived_validation(resolve(submission["stage1_archive"]), submission["stage1_archive_sha256"],
                                    ["validation_08.npz"], expected, data, rows)
    with np.load(previous / "bm25_ranks.npz", allow_pickle=False) as saved:
        if (saved["done"].item() != len(gold)
                or saved["identity"].item() != fingerprint(read_json(previous / "execution.json"))):
            raise ValueError("Saved BM25 rankings are incomplete or do not match the hybrid run")
        bm25, bm25_scores = saved["rows"], saved["scores"]
    bm25_run = resolve(stage1["bm25_run"])
    check_hashes(bm25_run, expected["bm25_sha256"])
    reference_lexical = np.load(bm25_run / "train_gold/top_indices.npy", allow_pickle=False)[rows]
    np.testing.assert_array_equal(bm25[:, :100], reference_lexical)
    with np.load(previous / "candidates.npz", allow_pickle=False) as saved:
        rrf = saved["top_indices"]
    fusion = hybrid["fusion"]
    dense_pair = (dense["top_rows"][:, :fusion["dense_depth"]], dense["top_scores"][:, :fusion["dense_depth"]])
    bm25_prefix = bm25[:, :fusion["bm25_depth"]]
    np.testing.assert_array_equal(rrf, hybrid_candidates(dense_pair[0], bm25_prefix, 100,
                                                        fusion["constant"], fusion["bm25_weight"]))
    output = run_directory(args.run_id)
    output.mkdir(parents=True, exist_ok=False)
    ltr_options = evaluation["lambdamart"]
    folds = np.array_split(np.random.default_rng(ltr_options["seed"]).permutation(len(rows)), ltr_options["folds"])
    norm, grid = column_rrf(dense_pair, bm25_prefix, gold, len(catalog_ids), fusion, config["column"], folds)
    bases = {"rrf": rrf, **{f"rrf_column_{name}": row["rows"] for name, row in norm.items()}}
    signals, planted = memory_signals(train, valid, lookup, config["memory"],
                                      load_memory_config(resolve(config["memory_config"])))
    if np.any(signals["real"][0] == gold) or np.any(signals["paired_control"][0] == gold):
        raise ValueError("A control memory bank unexpectedly retrieved a validation gold product")
    memory = run_memory(bases, signals, gold, config["memory"])
    write_json(output / "rrf_experiments.json", {
        "metrics": {name: assess(ranked, gold, rrf) for name, ranked in bases.items()},
        "grid": grid, "memory": memory,
    })
    print("Completed RRF and review memory experiments", flush=True)

    sources = (dense_pair, (epoch8["top_rows"], epoch8["top_scores"]), (stage2["top_rows"], stage2["top_scores"]),
               (bm25[:, :100], bm25_scores[:, :100]))
    bases.update(ltr_candidates(sources, gold, len(catalog_ids), ltr_options, config["column"], args.cpu_threads))
    previous_metrics = read_json(previous / "metrics.json")
    if assess(bases["ltr"], gold) != previous_metrics["lambda_three_checkpoints_hub"]:
        raise ValueError("Out-of-fold LambdaMART did not reproduce the baseline metrics")
    norm_metrics = {name: assess(ranked, gold, bases["ltr"] if name.startswith("ltr") else rrf)
                    for name, ranked in bases.items()}
    memory = run_memory(bases, signals, gold, config["memory"])
    synthetic_mask = np.isin(np.arange(len(rows)), planted)
    synthetic_hits = signals["simulated"][0] == gold
    if np.any(synthetic_hits & ~synthetic_mask):
        raise ValueError("Simulated memory matched a gold product outside the planted subset")
    write_json(output / "metrics.json", {
        "column": norm_metrics, "column_grid": grid, "memory": memory,
        "rrf_column_fold_choices": {name: row["fold_choices"] for name, row in norm.items()},
        "synthetic_products": len(planted), "simulated_nearest_gold_within_planted": int(synthetic_hits.sum()),
    })
    atomic_npz(output / "dev_candidates.npz", query_rows=rows, **bases)
    write_report(output, norm_metrics, memory, len(rows), len(planted), config["memory"])
    write_json(output / "summary.json", {
        "status": "complete", "queries": len(rows), "originals_verified": originals, "config": config,
        "inputs": data.hashes, "previous_run_sha256": file_sha256(previous / "summary.json"),
        "bm25_archive_sha256": file_sha256(previous / "bm25_ranks.npz"),
        "artifact_sha256": {name: file_sha256(output / name)
                            for name in ("metrics.json", "comparison.md", "dev_candidates.npz")},
    })
    print(f"Completed {output}", flush=True)
