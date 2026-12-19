"""Export cached QQ formula comparisons while freezing the same-leaf 3x bare slots."""

import argparse
import csv
from itertools import combinations

import numpy as np

from .qq_category_probe import adjustments
from .qq_postprocess import protect_bare
from .qq_transfer import column, replay_precolumn, support
from .rank_recovery import read_test
from ..common.io import file_sha256, read_json, resolve, save_json, verify_originals
from ..common.submission import validate_submission, write_submission
from ..data.loading import load_raw_source
from ..reranker.same_leaf_kaggle_prepare import BASELINE, BASELINE_SHA256


RUN = "runs/r2_same_leaf_top30_kaggle_20261218"


def read_ranking(path, digest, queries, products, product_rows):
    if file_sha256(path) != digest:
        raise ValueError(f"Archived control has a different hash: {path.name}")
    validate_submission(path, queries, products)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        return np.array([[product_rows[item] for item in row[1:]] for row in reader], dtype=np.int32)


def preserve_retained_slots(current, ranked, linked):
    """Fill only vacated reference slots in the order of the proposed replacements."""
    shared = current[:, :, None] == ranked[:, None, :]
    remove = linked[current] & ~shared.any(axis=2)
    add = linked[ranked] & ~shared.any(axis=1)
    if not np.array_equal(remove.sum(1), add.sum(1)):
        raise ValueError("Reference slot counts differ")
    result = current.copy()
    result[remove] = ranked[add]
    return result


def signed_margin_swap(current, items, final, qq, linked, weight):
    """Challenge one weakest reference slot with a positive-QQ, higher-QQ candidate."""
    columns = np.empty_like(current)
    for q, row in enumerate(items):
        lookup = {item: col for col, item in enumerate(row)}
        columns[q] = [lookup[item] for item in current[q]]
    row = np.arange(len(current))
    top = np.zeros_like(linked)
    np.put_along_axis(top, columns, True, axis=1)
    top_linked = top & linked
    linked_count = top_linked.sum(1)
    top_order = np.argsort(-np.where(top_linked, final, -np.inf), axis=1, kind="stable")[:, :10]
    anchor = top_order[row, np.maximum(linked_count-1, 0)]
    relative = qq-qq[row, anchor, None]
    eligible = linked & (qq > 0.) & (relative > 0.) & ~top & (linked_count[:, None] > 0)
    margin = np.where(eligible, final-final[row, anchor, None]+weight*relative, -np.inf)
    candidate = margin.argmax(1)
    change = margin[row, candidate] > 0.
    result = current.copy()
    slot = (columns == anchor[:, None]).argmax(1)
    result[row[change], slot[change]] = items[row[change], candidate[change]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--signed-weight", type=float, required=True)
    parser.add_argument("--positive-weights", type=float, nargs="+", required=True)
    args = parser.parse_args()
    config = read_json(resolve("configs/qq_postprocess_086514.json"))
    current_weight = config["qq_signed_weight"]
    if not np.isfinite(args.signed_weight) or args.signed_weight <= 0.:
        parser.error("--signed-weight must be positive and finite")
    if (any(not np.isfinite(w) or w <= current_weight for w in args.positive_weights)
            or len(set(args.positive_weights)) != len(args.positive_weights)):
        parser.error("--positive-weights must be distinct and above the control weight")
    output = resolve(args.output)
    if output.exists():
        parser.error("--output already exists")

    verified = verify_originals()
    catalog, train, test = (load_raw_source(k)[0] for k in ("catalog", "train_gold", "test_queries"))
    plan, data, items, _, _, queries, products, source = read_test(catalog, test)
    product_rows = {item: row for row, item in enumerate(products)}
    sizes = support(len(products), np.array([product_rows[row["item_id"]] for row in train]),
                    [row["category_path"] for row in train])
    linked = sizes > 0
    pool_linked = linked[items]
    strength = plan["column_strength"]
    pre = replay_precolumn(config["test_root"], plan, data)
    qq = pre-replay_precolumn(config["test_root"], plan, data, qq_weight=0.)
    if (qq[~pool_linked] != 0.).any():
        raise ValueError("Cached QQ assigns a score to a candidate without a reference")
    base_pre = pre+adjustments(sizes, config["category"])["incumbent"][items]
    positive = np.maximum(qq, 0.)
    parent = column(items, base_pre, len(products), strength)
    final = column(items, base_pre+(current_weight-1.)*positive, len(products), strength)

    baseline = read_ranking(resolve(BASELINE), BASELINE_SHA256, queries, products, product_rows)
    if not np.array_equal(protect_bare(items, parent, final, pool_linked), baseline):
        raise ValueError("Failed to replay the 0.86524 QQ control")
    control_dir = resolve(RUN) / "rank10_diagnostics"
    control = read_json(control_dir / "summary.json")["variants"]["3"]
    current = read_ranking(control_dir / control["file"], control["sha256"], queries, products, product_rows)
    current_linked = linked[current]
    if not np.array_equal(np.where(current_linked, current, -1), np.where(linked[baseline], baseline, -1)):
        raise ValueError("The 3x control has different reference slots from its QQ baseline")

    signed_name = f"one_slot_QQ_signed_margin_plus_{args.signed_weight:g}"
    predictions = {signed_name: signed_margin_swap(current, items, final, qq, pool_linked, args.signed_weight)}
    filenames = {signed_name: f"qq_086554_one_ref_signed_margin_{args.signed_weight:g}.csv"}
    for weight in args.positive_weights:
        name = f"positive_before_column_plus_{weight-current_weight:g}"
        scores = column(items, base_pre+(weight-1.)*positive, len(products), strength)
        ranked = protect_bare(items, parent, scores, pool_linked)
        predictions[name] = preserve_retained_slots(current, ranked, linked)
        filenames[name] = f"qq_086554_positive_precolumn_{weight:g}x.csv"

    analysis = read_json(resolve(RUN) / "postprocess_search" / "qq_positive_formula_dev.json")
    test_scope = analysis["test_scope_only"]
    if test_scope["queries"] != len(queries) or test_scope["x3_csv_sha256"] != control["sha256"]:
        raise ValueError("Formula analysis uses a different test control")
    records = {}
    for name, prediction in predictions.items():
        changed = prediction != current
        replacements = changed.sum(1)
        if not np.array_equal(linked[prediction], current_linked) or (changed & ~current_linked).any():
            raise ValueError(f"{name} changed a protected slot")
        counts = {"changed_queries": int((replacements > 0).sum()),
                  "reference_replacements": int(replacements.sum()),
                  "multiple_replacements": int((replacements > 1).sum())}
        expected = test_scope["variants"].get(name)
        if expected is not None and counts != expected:
            raise ValueError(f"{name} differs from the previously measured test movement")
        records[name] = {**counts, "development": analysis["variants"].get(name), "file": filenames[name]}

    output.mkdir(parents=True, exist_ok=False)
    for name, prediction in predictions.items():
        path = output / filenames[name]
        validation = write_submission(path, queries, products, prediction)
        records[name].update(sha256=file_sha256(path), validation=validation)
        print(f"{path.name}: {records[name]['changed_queries']:,} changed queries", flush=True)
    comparison = {}
    for a, b in combinations(predictions, 2):
        comparison[f"{a} vs {b}"] = int((np.sort(predictions[a], axis=1) != np.sort(predictions[b], axis=1)).any(1).sum())
    save_json(output / "summary.json", {"original_files_verified": verified, "qq_source_csv_sha256": source,
                                        "control_public_score": .86554, "control_csv_sha256": control["sha256"],
                                        "control_positive_weight": current_weight, "signed_margin_weight": args.signed_weight,
                                        "positive_weights": args.positive_weights, "variants": records,
                                        "pairwise_membership_changes": comparison})


if __name__ == "__main__":
    main()
