"""Offline audit of existing submissions. Public scores enter only the aggregate model."""

import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from ..common.io import check_hashes, file_sha256, fingerprint, read_json, resolve, save_json, verify_originals
from ..common.submission import validate_submission
from ..data.loading import load_raw_source
from ..postprocess.meta_evidence import bootstrap


RUNS = {
    "qq_one": "qq_top30_full_test_20261215",
    "r2_full": "dnew_r2full_kaggle_top500_fusion_then_column_norm_strength_3_20261204",
    "qq_zero": "qq_top30_qq_zero_control_20261215",
    "qq_five": "qq_top30_full_test_5rotations_20261215",
    "qq_boundary": "qq_boundary_submission_383706814",
    "qq_precol": "qq1_top30_column_before_qq_20261215",
    "qq_extra_col": "qq1_top30_qqcol1_finalcol3_20261215",
    "qq_frozen": "qq1_top30_frozen_r2_fusion_20261215",
    "r2_col2": "dnew_r2full_kaggle_top500_fusion_then_column_norm_strength_2_20261204",
    "r2_col35": "dnew_r2full_kaggle_top500_fusion_then_column_norm_strength_3p5_20261204",
    "r2_raw": "dnew_r2full_kaggle_top500_raw_20261204",
    "sinkhorn": "sinkhorn_r2full_kaggle_top500_20261204",
    "r3_fusion": "dnew_r3raw_kaggle_top300_rrf_column_norm_fusion_20261201",
    "cnew_fusion": "cnew_kaggle_top200_column_norm_fusion_20261207",
    "lambda": None,
}
BOUND_ARMS = ("qq_one", "r2_full", "qq_zero", "qq_five", "qq_boundary", "r2_raw", "lambda")


def dict_records(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from dict_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from dict_records(child)


def recorded_submissions():
    reports = resolve("reports")
    with (reports / "experiments.csv").open(encoding="utf-8-sig", newline="") as stream:
        ledger = list(csv.DictReader(stream))
    source_paths = sorted(reports.glob("*.json"))
    sources = [("experiments.csv", r) for r in ledger]
    sources.extend((path.name, r) for path in source_paths for r in dict_records(read_json(path)))
    records, names = {}, {}
    for source, row in sources:
        path = row.get("submission_file", row.get("file"))
        score = row.get("kaggle_recall_at_10")
        if not isinstance(path, str) or not path.endswith(".csv") or score in (None, ""):
            continue
        path = resolve(path).relative_to(resolve(".")).as_posix()
        ticks = int(Decimal(str(score)).scaleb(5))
        record = records.setdefault(path, {"scores": set(), "sources": set(), "receipts": set()})
        record["scores"].add(ticks)
        record["sources"].add(source)
        if row.get("submission_sha256"):
            record["receipts"].add(row["submission_sha256"])
        if row.get("run_id"):
            names[row["run_id"]] = path
    return records, names


def load_predictions(records):
    queries = [row["query_id"] for row in load_raw_source("test_queries")[0]]
    catalog = [row["item_id"] for row in load_raw_source("catalog")[0]]
    positions = {item: index for index, item in enumerate(catalog)}
    arrays, archive = {}, {}
    for relative, record in records.items():
        path = resolve(relative)
        if not path.is_file():
            archive[relative] = {"missing": True}
            continue
        validate_submission(path, queries, catalog)
        digest = file_sha256(path)
        if record["receipts"] - {digest}:
            raise ValueError(f"Recorded SHA-256 mismatch for {relative}")
        if len(record["scores"]) != 1:
            raise ValueError(f"Conflicting score records for {relative}")
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            next(reader)
            ranked = np.fromiter((positions[item] for row in reader for item in row[1:]), np.int32)
        ranked = ranked.reshape(-1, 10)
        arrays[relative] = ranked
        archive[relative] = {
            "score": next(iter(record["scores"])) / 100_000,
            "sha256": digest,
            "top10_set_sha256": sha256(np.sort(ranked, axis=1).astype("<i4").tobytes()).hexdigest(),
            "sha256_in_score_record": bool(record["receipts"]),
            "sources": sorted(record["sources"]),
        }
    return arrays, archive


def score_grid(ticks, number_of_queries):
    """Count scores consistent with a fixed evaluation size and five displayed decimals."""
    denominators = np.arange(1, number_of_queries + 1, dtype=np.int64)
    product = np.asarray(sorted(set(ticks)))[:, None] * denominators
    remainder = product % 100_000
    results = {}
    for rule, error in (("round", 2 * np.minimum(remainder, 100_000 - remainder)),
                        ("truncate", (-remainder) % 100_000)):
        count = (error < denominators).sum(axis=0)
        results[rule] = {"consistent_distinct_scores": int(count.max()),
                         "best_denominators": denominators[count == count.max()].tolist()}
    return results


def compatible_count(score, denominator):
    tick = round(score * 100_000)
    hit_count = (tick * denominator + 99_999) // 100_000
    if hit_count * 100_000 < (tick + 1) * denominator:
        return hit_count
    return None


def compare_sets(before, after):
    common = (before[:, :, None] == after[:, None, :]).any(axis=2)
    changed = 10 - common.sum(axis=1)
    return {"queries_with_membership_change": int((changed > 0).sum()),
            "queries_with_top1_change": int((before[:, 0] != after[:, 0]).sum()),
            "queries_with_one_swap": int((changed == 1).sum()),
            "total_swaps": int(changed.sum()),
            "removed_by_old_rank": (~common).sum(axis=0).tolist()}


def consensus(old, boundary, lexical):
    majority = np.empty_like(old)
    last_slot = old.copy()
    for i, (base, first, second) in enumerate(zip(old, boundary, lexical, strict=True)):
        base_order = {item: rank for rank, item in enumerate(base)}
        other_order = {item: rank for rank, item in enumerate(first)}
        votes = Counter([*base, *first, *second])
        majority[i] = sorted(votes, key=lambda item: (-votes[item], base_order.get(item, 10),
                                                      other_order.get(item, 10), item))[:10]
        addition = (set(first) & set(second)) - set(base)
        if len(addition) == 1 and base[-1] not in first and base[-1] not in second:
            last_slot[i, -1] = next(iter(addition))
    return {"majority": majority, "corroborated_rank10": last_slot}


def signature_ambiguity(arrays, best):
    methods = np.stack(list(arrays.values()), axis=1)
    bits = [1 << k for k in range(methods.shape[1])]
    ambiguity = Counter()
    union_sizes = []
    for query, baseline in zip(methods, best, strict=True):
        masks = defaultdict(int)
        for bit, ordered in zip(bits, query.tolist(), strict=True):
            for item in ordered:
                masks[item] |= bit
        frequency = Counter(masks.values())
        ambiguity[sum(frequency[masks[int(item)]] > 1 for item in baseline)] += 1
        union_sizes.append(len(masks))
    return {"historical_union_size_p10_median_p90": np.percentile(union_sizes, [10, 50, 90]).tolist(),
            "queries_by_number_of_best_top10_candidates_with_identical_hit_signatures":
                {k: ambiguity[k] for k in range(11)}}


def joint_bounds(panel, counts, denominator):
    """A column represents a possible public hit signature for a group of equivalent queries."""
    rows = np.stack(list(panel.values()), axis=1)
    query_groups = Counter()
    bits = (1 << np.arange(rows.shape[1], dtype=np.int64)).tolist()
    for query in rows:
        signatures = defaultdict(int)
        for bit, ordered in zip(bits, query.tolist(), strict=True):
            for item in ordered:
                signatures[item] |= bit
        query_groups[tuple(sorted(set(signatures.values())))] += 1

    matrix_row, matrix_col, masks = [], [], []
    count_rows = len(counts)
    group_rows = len(query_groups)
    for group, choices in enumerate(query_groups):
        for mask in choices:
            col = len(masks)
            masks.append(mask)
            matrix_row.extend([group, group_rows])
            matrix_col.extend([col, col])
            for k, bit in enumerate(bits[:count_rows]):
                if mask & bit:
                    matrix_row.append(group_rows + 1 + k)
                    matrix_col.append(col)
    matrix = coo_matrix((np.ones(len(matrix_row)), (matrix_row, matrix_col)),
                        shape=(group_rows + 1 + count_rows, len(masks))).tocsr()
    capacity = np.array([*query_groups.values(), denominator])
    totals = np.array(list(counts.values()))
    capacity_matrix = matrix[:group_rows + 1]
    score_matrix = matrix[group_rows + 1:]
    masks = np.array(masks, dtype=np.int64)
    bit_for = dict(zip(panel, bits, strict=True))
    base_hit = (masks & bit_for["qq_one"]) != 0
    other_qq = bit_for["qq_five"] | bit_for["qq_boundary"]
    strong = other_qq | bit_for["r2_full"]
    scored = (1 << count_rows) - 1
    objectives = {
        "qq_one_misses_recoverable_by_other_qq": (~base_hit) & ((masks & other_qq) != 0),
        "qq_one_hits_absent_from_other_qq": base_hit & ((masks & other_qq) == 0),
        "qq_one_misses_recoverable_by_r2_or_other_qq": (~base_hit) & ((masks & strong) != 0),
        "gold_in_all_four_strong_top10s": base_hit & ((masks & strong) == strong),
        "qq_one_misses_recoverable_by_any_scored_panel_arm": (~base_hit) & ((masks & scored) != 0),
    }
    for name in ("majority", "corroborated_rank10"):
        objectives[f"{name}_net_public_hits_vs_qq_one"] = (
            ((masks & bit_for[name]) != 0).astype(int) - base_hit)
    bounds = {}
    for name, selected in objectives.items():
        objective = selected.astype(float)
        extrema = []
        for sign in (1, -1):
            result = linprog(sign * objective, A_ub=capacity_matrix, b_ub=capacity,
                             A_eq=score_matrix, b_eq=totals, method="highs-ipm",
                             options={"time_limit": 30})
            if not result.success:
                extrema = []
                print(f"{name}: {result.message}", flush=True)
                break
            extrema.append(sign * result.fun)
        if extrema:
            bounds[name] = [int(np.ceil(extrema[0] - 1e-5)), int(np.floor(extrema[1] + 1e-5))]
            print(f"{name}: {bounds[name]}", flush=True)
    return {"status": "feasible LP relaxation" if bounds else "no bounds solved",
            "query_groups": group_rows, "variables": len(masks),
            "queries_in_groups_of_size_gt_1": sum(n for n in query_groups.values() if n > 1),
            "bounds_on_public_query_counts": bounds}


def load_development():
    root = resolve("runs/qq_boundary_dev_20261216")
    outputs = resolve("runs/qq_boundary_return_20261216")
    plan = read_json(root / "packet/plan.json")
    receipt = read_json(outputs / "predictions.json")
    if receipt["plan_identity"] != fingerprint(plan) or receipt.get("smoke"):
        raise ValueError("Development provenance mismatch")
    check_hashes(root, {"labels.npz": plan["label_sha256"],
                        "packet/development.npz": plan["hashes"]["development.npz"]})
    check_hashes(outputs, {"predictions.npz": receipt["predictions_sha256"]})
    with np.load(root / "labels.npz") as labels, np.load(outputs / "predictions.npz") as pred, \
            np.load(root / "packet/development.npz") as evidence:
        if not (np.array_equal(pred["queries"], labels["queries"])
                and np.array_equal(pred["queries"], evidence["queries"])):
            raise ValueError("Development query order mismatch")
        return (plan["fit_queries"], labels["gold"], labels["attached"], evidence["candidates"],
                {name: pred[name] for name in pred.files if name != "queries"})


def development_audit():
    count, gold, attached, pool, arms = load_development()
    policies = consensus(arms["old_qq"], arms["boundary_qq"], arms["lexical_qq"])
    hits = {name: (pred == gold[:, None]).any(axis=1) for name, pred in (arms | policies).items()}
    old = hits["old_qq"]
    others = hits["boundary_qq"] | hits["lexical_qq"]
    fit_selected = max(["old_qq", *policies], key=lambda name: int(hits[name][:count].sum()))
    report = {"fit_selected_policy": fit_selected}
    for name, sl in (("fit", slice(None, count)), ("assessment", slice(count, None))):
        metrics = {}
        for arm, correct in hits.items():
            delta = correct[sl].astype(int) - old[sl]
            metrics[arm] = {"hits": int(correct[sl].sum()), "wins_vs_old": int((delta == 1).sum()),
                            "losses_vs_old": int((delta == -1).sum()),
                            "delta_ci95_pp": bootstrap(delta * 100, 10_000, 42)}
        candidates = pool[sl] == gold[sl, None]
        missing = ~old[sl]
        retrieval_rank = np.where(candidates.any(axis=1), candidates.argmax(axis=1) + 1, pool.shape[1] + 1)
        rank_counts = {}
        for lo, hi in ((1, 10), (11, 30), (31, 100), (101, 200), (201, 500)):
            in_range = (retrieval_rank >= lo) & (retrieval_rank <= hi)
            rank_counts[f"{lo}-{hi}"] = {"queries": int(in_range.sum()), "misses": int((in_range & missing).sum())}
        half = {"queries": len(missing), "arms": metrics,
                "old_qq_misses_recovered_by_other_qq": int((missing & others[sl]).sum()),
                "old_qq_misses_recovered_by_r2_or_other_qq": int((missing & (others | hits["r2"])[sl]).sum()),
                "miss_with_gold_in_retrieval_top200": int((missing & candidates[:, :200].any(axis=1)).sum()),
                "miss_with_gold_at_retrieval_201_to_500": int((missing & candidates[:, 200:].any(axis=1)).sum()),
                "miss_with_gold_outside_top500": int((missing & ~candidates.any(axis=1)).sum()),
                "by_gold_retrieval_rank": rank_counts,
                "with_reference_misses": int((missing & attached[sl]).sum()),
                "without_reference_misses": int((missing & ~attached[sl]).sum())}
        report[name] = half
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    originals = verify_originals()
    records, names = recorded_submissions()
    arrays, archive = load_predictions(records)
    aliases = {name: names.get(run) for name, run in RUNS.items()}
    aliases["lambda"] = "runs/contriever_hybrid_kaggle_test_exports/contriever_hybrid_lambda_submission.csv"
    best = arrays[aliases["qq_one"]]
    n = len(best)
    valid = {key: archive[key] for key in arrays}
    ticks = [round(v["score"] * 100_000) for v in valid.values()]
    denominators = score_grid(ticks, n)
    public_n = n // 2
    counts = {key: compatible_count(v["score"], public_n) for key, v in valid.items()}
    comparison_pairs = [
        ("r2_full", "qq_one"), ("qq_zero", "qq_one"), ("qq_one", "qq_five"),
        ("qq_one", "qq_boundary"), ("qq_one", "qq_precol"), ("qq_one", "qq_extra_col"),
        ("qq_one", "qq_frozen"), ("r2_col2", "r2_full"), ("r2_col35", "r2_full"),
        ("r2_raw", "r2_full"), ("sinkhorn", "r2_full"), ("r3_fusion", "r2_full"),
    ]
    comparisons = {}
    for before, after in comparison_pairs:
        first, second = aliases[before], aliases[after]
        row = compare_sets(arrays[first], arrays[second])
        row["public_score_delta_pp"] = round((archive[second]["score"] - archive[first]["score"]) * 100, 6)
        if counts[first] is not None and counts[second] is not None:
            row["conditional_net_public_hits"] = counts[second] - counts[first]
        comparisons[f"{before}_to_{after}"] = row

    panel = {name: arrays[aliases[name]] for name in BOUND_ARMS}
    panel_counts = {name: counts[aliases[name]] for name in BOUND_ARMS}
    if any(count is None for count in panel_counts.values()):
        raise ValueError("Selected panel contains an incompatible conditional score")
    hypothetical = consensus(panel["qq_one"], panel["qq_boundary"], panel["qq_five"])
    report = {"originals_verified": originals, "queries_per_csv": n, "scored_files": len(arrays),
              "distinct_top10_set_matrices": len({v["top10_set_sha256"] for v in valid.values()}),
              "distinct_recorded_scores": len(set(ticks)), "score_grid": denominators,
              "conditional_denominator_and_rule": [public_n, "truncate"],
              "incompatible_files": [key for key, val in counts.items() if val is None],
              "main_comparisons": comparisons, "panel_counts": panel_counts,
              "hypothetical_test_comparisons": {name: compare_sets(best, arr) for name, arr in hypothetical.items()},
              "signature_ambiguity": signature_ambiguity(arrays, best),
              "development": development_audit(), "archive": archive}
    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, report)
    print(f"Validated {len(arrays)} submissions. Solving joint bounds.", flush=True)
    report["joint_bounds"] = joint_bounds(panel | hypothetical, panel_counts, public_n)
    save_json(output, report)
    print(f"Saved aggregate audit with {len(arrays)} validated submissions to {output}")
