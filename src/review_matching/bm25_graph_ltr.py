"""Add BM25 graph features to the Contriever hybrid LambdaMART and compare objectives.

Development check on the 2,000 Stage 1 validation queries. The graph uses the
saved BM25 Top-100 of all 20,000 labelled queries, so its density matches the
19,858-query test graph. Variants: {base, base + graph} x {lambdarank, binary},
evaluated with the same query 5-fold split as the existing hybrid LambdaMART.
"""

import argparse
from pathlib import Path

import numpy as np

from .bm25_graph import FEATURE_NAMES, BM25Graph
from .category_hierarchy import stratified_split
from .contriever_hybrid_evaluation import MISS, archived_validation, lambdamart_ranks, score_features
from .contriever_maxsim_data import fingerprint
from .contriever_submission import load_contriever_data, load_stage1
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256
from .lora_training import run_directory
from .ltr_lambdamart import lambda_parameters
from .maxsim_experiment import atomic_npz
from .paths import PROJECT_ROOT
from .review_memory import verify_originals


SOURCES = ("epoch5", "epoch8", "stage2", "bm25")
BASE_NAMES = tuple(f"{s}_{k}" for s in SOURCES for k in ("rank", "score", "minmax")) + tuple(
    f"{s}_popularity_2k" for s in SOURCES)
CUTOFFS = (10, 50, 100, 200)


def binary_parameters(params):
    """Same trees and seeds as LambdaMART, pointwise log loss over every candidate."""
    result = {key: value for key, value in params.items()
              if key not in {"label_gain", "lambdarank_truncation_level"}}
    result["objective"] = "binary"
    return result


def recall(ranks):
    return {f"recall@{k}": float(np.mean(ranks <= k)) for k in CUTOFFS}


def paired(ranks, reference, cutoff, seed, samples):
    hit, base = ranks <= cutoff, reference <= cutoff
    won, lost = int((hit & ~base).sum()), int((~hit & base).sum())
    n = len(hit)
    draws = np.random.default_rng(seed).multinomial(n, [won / n, lost / n, 1 - (won + lost) / n], size=samples)
    interval = np.quantile((draws[:, 0] - draws[:, 1]) / n, [.025, .975])
    return {"delta": (won - lost) / n, "new_hits": won, "new_misses": lost,
            "paired_bootstrap_95_interval": interval.tolist()}


def importance(features, labels, params, options):
    """Gain share of each column for one model fitted on every covered query (descriptive only)."""
    import lightgbm as lgb

    covered = [i for i, y in enumerate(labels) if y.any()]
    dataset = lgb.Dataset(np.concatenate([features[i] for i in covered]),
                          label=np.concatenate([labels[i] for i in covered]),
                          group=[len(labels[i]) for i in covered])
    model = lgb.train(params, dataset, num_boost_round=options["rounds"])
    gain = model.feature_importance("gain")
    return dict(zip(BASE_NAMES + FEATURE_NAMES, (gain / gain.sum()).round(5).tolist()))


def write_report(output, metrics, comparisons, coverage):
    labels = {"lambdarank_base": "LambdaMART · 기존 특성 (기준)", "lambdarank_graph": "LambdaMART · + BM25 그래프",
              "binary_base": "Binary · 기존 특성", "binary_graph": "Binary · + BM25 그래프"}
    lines = ["# BM25 그래프 특성 · 학습 목표 비교", "",
             "Stage 1 검증 쿼리 2,000개, 쿼리 단위 5-fold (기존 hybrid LambdaMART와 같은 fold). cross-encoder 적용 전.", "",
             "| 방법 | R@10 | R@50 | R@100 | R@200 |", "|---|---:|---:|---:|---:|"]
    for name, row in metrics.items():
        lines.append(f"| {labels[name]} | " + " | ".join(f"{row[f'recall@{k}']:.2%}" for k in CUTOFFS) + " |")
    lines += ["", "## 기준 대비 쌍 비교 (Δ%p, 95% 부트스트랩 구간)", "",
              "| 방법 | " + " | ".join(f"R@{k}" for k in CUTOFFS) + " |", "|---|" + "---:|" * len(CUTOFFS)]
    for name, rows in comparisons.items():
        cells = [f"{row['delta']:+.2%} [{row['paired_bootstrap_95_interval'][0]:+.2%}, "
                 f"{row['paired_bootstrap_95_interval'][1]:+.2%}]" for row in rows.values()]
        lines.append(f"| {labels[name]} | " + " | ".join(cells) + " |")
    lines += ["", "## 그래프 커버리지", "",
              f"- 검증 정답이 BM25 Top-100 안: {coverage['gold_in_bm25_top100']:.2%}",
              f"- RRF Top-100 후보 중 자기 BM25 Top-100 안 (자기 엣지 특성 정의): "
              f"{coverage['rrf_top100_in_own_bm25']:.2%}",
              f"- 전체 후보 중 다른 쿼리가 한 번 이상 연결한 상품: {coverage['candidates_with_other_claims']:.2%}",
              "", "그래프는 학습 쿼리 20,000개의 BM25 Top-100으로 만들고 자기 자신의 엣지는 상품 쪽 집계에서 뺍니다. "
              "softmax 온도는 설정값이며 이 개발셋으로 고르지 않았습니다. 이 개발셋은 이전 실험에서 반복 사용되었습니다."]
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/bm25_graph_ltr.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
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
    if (read_json(previous / "query_ids.json") != [row["query_id"] for row in valid]
            or read_json(previous / "catalog_ids.json") != catalog_ids):
        raise ValueError("Saved hybrid candidates use a different query or catalog order")
    lookup = {key: i for i, key in enumerate(catalog_ids)}
    gold = np.asarray([lookup[row["item_id"]] for row in valid])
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

    # The graph: every labelled query's saved BM25 Top-100, in data.train order.
    bm25_run = resolve(stage1["bm25_run"])
    check_hashes(bm25_run, expected["bm25_sha256"])
    if read_json(bm25_run / "train_gold/query_ids.json") != [row["query_id"] for row in data.train]:
        raise ValueError("BM25 graph rows are not in training query order")
    graph_rows = np.load(bm25_run / "train_gold/top_indices.npy", allow_pickle=False)
    graph_scores = np.load(bm25_run / "train_gold/top_scores.npy", allow_pickle=False)
    np.testing.assert_array_equal(bm25[:, :100], graph_rows[rows])
    np.testing.assert_allclose(bm25_scores[:, :100], graph_scores[rows], rtol=1e-9, atol=0)
    graph = BM25Graph(graph_rows, graph_scores, len(catalog_ids), config["graph"]["temperature"])
    print(f"Graph {graph.stats()}", flush=True)

    fusion = hybrid["fusion"]
    sources = ((dense["top_rows"][:, :fusion["dense_depth"]], dense["top_scores"][:, :fusion["dense_depth"]]),
               (epoch8["top_rows"], epoch8["top_scores"]), (stage2["top_rows"], stage2["top_scores"]),
               (bm25[:, :100], bm25_scores[:, :100]))
    popularity = [np.bincount(source[:, :100].ravel(), minlength=len(catalog_ids)) for source, _ in sources]
    features, labels, sizes, claimed = [], [], [], 0
    for i, target in enumerate(gold):
        ids, base = score_features(sources, i, popularity)
        if base.shape[1] != len(BASE_NAMES):
            raise ValueError("Unexpected base LambdaMART feature width")
        extra = graph.features(rows[i], ids)
        features.append(np.column_stack([base, extra]))
        labels.append((ids == target).astype(np.int8))
        sizes.append(len(ids))
        claimed += int(np.count_nonzero(extra[:, 0] > 0))
    with np.load(previous / "candidates.npz", allow_pickle=False) as saved:
        rrf = saved["top_indices"]
    coverage = {
        "gold_in_bm25_top100": float(np.mean((graph_rows[rows] == gold[:, None]).any(axis=1))),
        "rrf_top100_in_own_bm25": float(np.mean([np.isin(rrf[i], graph_rows[q]).mean() for i, q in enumerate(rows)])),
        "candidates_with_other_claims": claimed / sum(sizes),
        "candidates_per_query": {"mean": float(np.mean(sizes)), "min": int(min(sizes)), "max": int(max(sizes))},
    }
    print(f"Coverage {coverage}", flush=True)

    options = evaluation["lambdamart"]
    lambdarank = lambda_parameters({**options, "cpu_threads": args.cpu_threads}, options["seed"])
    objectives = {"lambdarank": lambdarank, "binary": binary_parameters(lambdarank)}
    ranks = {}
    for objective, params in objectives.items():
        for name, columns in (("base", slice(len(BASE_NAMES))), ("graph", slice(None))):
            print(f"Running out-of-fold {objective}_{name}", flush=True)
            ranks[f"{objective}_{name}"] = lambdamart_ranks(features, labels, columns, params, options)
    reference = read_json(previous / "metrics.json")["lambda_three_checkpoints_hub"]
    reproduced = {k: v for k, v in recall(ranks["lambdarank_base"]).items() if k in reference}
    if reproduced != reference:
        raise ValueError(f"Baseline LambdaMART not reproduced: {reproduced} != {reference}")
    metrics = {name: recall(value) for name, value in ranks.items()}
    seed, samples = config["bootstrap_seed"], config["bootstrap_samples"]
    comparisons = {name: {f"recall@{k}": paired(value, ranks["lambdarank_base"], k, seed, samples) for k in CUTOFFS}
                   for name, value in ranks.items() if name != "lambdarank_base"}
    gains = importance(features, labels, lambdarank, options)

    output = run_directory(args.run_id)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    atomic_npz(output / "gold_ranks.npz", query_rows=rows, **{name: value for name, value in ranks.items()})
    write_json(output / "metrics.json", {
        "metrics": metrics, "paired_vs_lambdarank_base": comparisons, "coverage": coverage,
        "graph": graph.stats(), "lambdarank_gain_share": gains, "miss_rank": int(MISS),
        "baseline_reproduced": reproduced,
    })
    write_report(output, metrics, comparisons, coverage)
    code = [Path(__file__), Path(__file__).with_name("bm25_graph.py"), PROJECT_ROOT / "scripts/bm25_graph_ltr.py"]
    write_json(output / "summary.json", {
        "status": "complete", "queries": len(rows), "originals_verified": originals, "config": config,
        "inputs": data.hashes, "bm25_graph_run": str(Path(stage1["bm25_run"]).as_posix()),
        "previous_run_sha256": file_sha256(previous / "summary.json"),
        "source_sha256": {p.resolve().relative_to(PROJECT_ROOT).as_posix(): file_sha256(p) for p in code},
        "artifact_sha256": {name: file_sha256(output / name)
                            for name in ("config.json", "metrics.json", "comparison.md", "gold_ranks.npz")},
    })
    print(f"Completed {output}", flush=True)
