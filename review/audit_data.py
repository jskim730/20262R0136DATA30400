"""Audit supplied files locally; emit aggregate statistics, never review text.

Uses only the standard library. No network, modeling, preprocessing changes,
training, predictions, or modifications to the supplied files.
"""

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from review_matching.paths import project_path

DATA_FILES = (
    "catalog.json", "train_gold.json", "test_queries.json",
    "category_taxonomy.txt",
)
REFERENCE_FILES = ("final_project.pdf", "final_project_tutorial class.pdf", "dummy_baseline.ipynb")


def digest_file(path):
    # Match the manifest hash without requiring Python 3.11's file_digest.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).digest()


def distribution(values):
    values = sorted(values)
    if not values:
        return {"count": 0}

    def percentile(q):
        position = (len(values) - 1) * q
        lo = int(position)
        hi = min(lo + 1, len(values) - 1)
        return round(values[lo] + (values[hi] - values[lo]) * (position - lo), 2)

    return {
        "count": len(values), "min": values[0],
        "mean": round(sum(values) / len(values), 2),
        "p25": percentile(.25), "median": percentile(.5),
        "p75": percentile(.75), "p90": percentile(.9),
        "p95": percentile(.95), "p99": percentile(.99), "max": values[-1],
    }


def schema(rows):
    keys = sorted({key for row in rows for key in row})
    return {
        key: {
            "types": dict(Counter(type(row[key]).__name__ for row in rows if key in row)),
            "missing_key": sum(key not in row for row in rows),
        }
        for key in keys
    }


def text_stats(values):
    strings = [v for v in values if isinstance(v, str)]
    return {
        "null": sum(v is None for v in values),
        "blank_including_whitespace": sum(not v.strip() for v in strings),
        "literal_placeholder_strings": sum(v.strip().lower() in {"[]", "{}", "none", "null", "n/a", "nan"} for v in strings),
        "characters": distribution([len(v) for v in strings]),
        "whitespace_separated_words": distribution([len(v.split()) for v in strings]),
    }


def audit_queries(rows):
    reviews = [review for row in rows for review in row["reviews"]]
    texts = [r["text"] for r in reviews]
    text_counts = Counter(content_digest(text) for text in texts)
    record_counts = Counter(content_digest(r) for r in reviews)
    group_counts = Counter(content_digest(sorted(content_digest(r).hex() for r in row["reviews"])) for row in rows)
    timestamps = [r["timestamp"] for r in reviews]
    result = {
        "instances": len(rows), "schema": schema(rows),
        "unique_query_ids": len({r["query_id"] for r in rows}),
        "reviews_per_instance": dict(Counter(len(r["reviews"]) for r in rows)),
        "total_reviews": len(reviews), "review_schema": schema(reviews),
        "review_text": text_stats(texts),
        "group_text_characters_without_separator": distribution([sum(len(r["text"]) for r in row["reviews"]) for row in rows]),
        "rating_counts": dict(sorted(Counter(r["rating"] for r in reviews).items())),
        "helpful_vote": distribution([r["helpful_vote"] for r in reviews]),
        "negative_helpful_vote": sum(r["helpful_vote"] < 0 for r in reviews),
        "verified_purchase": dict(Counter(str(r["verified_purchase"]) for r in reviews)),
        "timestamp_raw": {"min": min(timestamps), "max": max(timestamps), "digit_counts": dict(Counter(len(str(t)) for t in timestamps))},
        "timestamp_utc_if_unix_milliseconds": {
            "min": datetime.fromtimestamp(min(timestamps) / 1000, timezone.utc).isoformat(),
            "max": datetime.fromtimestamp(max(timestamps) / 1000, timezone.utc).isoformat(),
        },
        "exact_duplicate_review_text_occurrences_beyond_first": sum(n - 1 for n in text_counts.values()),
        "exact_duplicate_review_record_occurrences_beyond_first": sum(n - 1 for n in record_counts.values()),
        "exact_duplicate_review_groups_ignoring_order_beyond_first": sum(n - 1 for n in group_counts.values()),
        "groups_with_repeated_text_inside_group": sum(len({r["text"] for r in row["reviews"]}) < len(row["reviews"]) for row in rows),
    }
    return result, text_counts, record_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=project_path("raw_data_dir"))
    parser.add_argument("--reference-dir", type=Path, default=project_path("reference_dir"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data_audit.json"))
    parser.add_argument("--summary", action="store_true", help="Print only counts and check results")
    args = parser.parse_args()
    root = args.data_dir.resolve()
    reference = args.reference_dir.resolve()
    source_paths = {name: root / name for name in DATA_FILES}
    source_paths.update({name: reference / name for name in REFERENCE_FILES if (reference / name).is_file()})
    original = {name: {"bytes": path.stat().st_size, "sha256": digest_file(path)} for name, path in source_paths.items()}
    manifest = json.loads((PROJECT_ROOT / "data" / "source_manifest.json").read_text(encoding="utf-8-sig"))
    expected = {Path(entry["path"]).name: entry for entry in manifest["files"]}
    catalog, train, test = [json.loads((root / name).read_text(encoding="utf-8")) for name in ("catalog.json", "train_gold.json", "test_queries.json")]
    taxonomy_lines = (root / "category_taxonomy.txt").read_text(encoding="utf-8").splitlines()
    taxonomy = [line.strip() for line in taxonomy_lines if line.strip()]
    catalog_ids = {r["item_id"] for r in catalog}
    train_ids = Counter(r["item_id"] for r in train)
    train_qids = {r["query_id"] for r in train}
    test_qids = {r["query_id"] for r in test}
    category_counts = Counter(r["category_path"] for r in train)
    item_categories = {}
    for row in train:
        item_categories.setdefault(row["item_id"], set()).add(row["category_path"])
    train_audit, train_texts, train_records = audit_queries(train)
    test_audit, test_texts, test_records = audit_queries(test)
    metadata_fields = ("title", "store", "features", "description")
    all_metadata = Counter(content_digest([r[f] for f in metadata_fields]) for r in catalog)
    nonempty_titles = Counter(r["title"].strip() for r in catalog if r["title"].strip())
    notebook_path = reference / "dummy_baseline.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8")) if notebook_path.is_file() else None
    code_cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"] if notebook else []
    for source in code_cells:
        ast.parse(source)
    checks = {
        "catalog_has_50000_unique_ids": len(catalog) == len(catalog_ids) == 50000,
        "train_has_20000_unique_query_ids": len(train) == len(train_qids) == 20000,
        "test_has_19858_unique_query_ids": len(test) == len(test_qids) == 19858,
        "all_instances_have_five_reviews": all(len(r["reviews"]) == 5 for r in train + test),
        "all_train_item_ids_in_catalog": set(train_ids) <= catalog_ids,
        "all_train_category_paths_in_taxonomy": set(category_counts) <= set(taxonomy),
        "taxonomy_has_500_unique_paths": len(taxonomy) == len(set(taxonomy)) == 500,
        "test_has_no_item_id_or_category_path": all("item_id" not in r and "category_path" not in r for r in test),
        "train_test_query_ids_disjoint": not (train_qids & test_qids),
        "all_review_texts_nonblank": all(r["text"].strip() for row in train + test for r in row["reviews"]),
        "supplied_files_match_source_manifest": all(
            name in expected and original[name]["sha256"] == expected[name]["sha256"]
            and original[name]["bytes"] == expected[name]["bytes"] for name in source_paths
        ),
    }
    if notebook is not None:
        checks["notebook_code_syntax_valid"] = True
    result = {
        "source_files": original,
        "optional_reference_files_not_present": [name for name in REFERENCE_FILES if name not in source_paths],
        "runtime": {"python_executable": sys.executable, "python_version": platform.python_version(), "platform": platform.platform()},
        "scope": "Local structural/integrity audit only. No raw review text is emitted; no networking or modeling.",
        "catalog": {
            "items": len(catalog), "unique_item_ids": len(catalog_ids), "schema": schema(catalog),
            "metadata": {f: text_stats([r[f] for r in catalog]) for f in metadata_fields},
            "all_metadata_fields_blank": sum(all(not r[f].strip() for f in metadata_fields) for r in catalog),
            "all_metadata_fields_except_store_blank": sum(all(not r[f].strip() for f in ("title", "features", "description")) for r in catalog),
            "exact_duplicate_metadata_occurrences_beyond_first_excluding_id": sum(n - 1 for n in all_metadata.values()),
            "duplicate_nonblank_stripped_title_occurrences_beyond_first": sum(n - 1 for n in nonempty_titles.values()),
        },
        "train": {**train_audit, "unique_labeled_item_ids": len(train_ids), "instances_per_labeled_item": distribution(list(train_ids.values())),
                  "catalog_items_without_train_label": len(catalog_ids - set(train_ids)),
                  "items_with_conflicting_category_paths": sum(len(c) > 1 for c in item_categories.values()),
                  "categories_observed": len(category_counts), "instances_per_category": distribution(list(category_counts.values())),
                  "category_counts": dict(sorted(category_counts.items()))},
        "test": test_audit,
        "cross_split": {
            "query_id_overlap_count": len(train_qids & test_qids),
            "distinct_exact_review_text_overlap_count": len(train_texts.keys() & test_texts.keys()),
            "test_review_occurrences_with_text_present_in_train": sum(n for key, n in test_texts.items() if key in train_texts),
            "distinct_exact_full_review_record_overlap_count": len(train_records.keys() & test_records.keys()),
            "test_review_occurrences_with_full_record_present_in_train": sum(n for key, n in test_records.items() if key in train_records),
            "test_product_overlap_with_train": "Unknown: test labels are not supplied. Text equality alone does not establish product identity.",
        },
        "taxonomy": {"lines": len(taxonomy_lines), "nonblank_paths": len(taxonomy), "unique_paths": len(set(taxonomy)),
                     "path_depth_counts": dict(Counter(len(p.split(" > ")) for p in taxonomy)),
                     "top_level_counts": dict(sorted(Counter(p.split(" > ")[0] for p in taxonomy).items())),
                     "paths_not_observed_in_train": len(set(taxonomy) - set(category_counts))},
        "notebook": {"code_cells": len(code_cells) if notebook else None, "syntax_valid": True if notebook else None,
                     "executed": False, "status": "syntax_checked" if notebook else "reference_not_present_skipped",
                     "purpose": "Random output-format demonstration only"},
        "checks": checks,
    }
    final_hashes = {name: digest_file(path) for name, path in source_paths.items()}
    result["checks"]["supplied_files_unchanged_during_audit"] = all(original[n]["sha256"] == final_hashes[n] for n in source_paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    compact = {k: v for k, v in result.items() if k not in {"source_files"}}
    compact["train"] = {k: v for k, v in result["train"].items() if k != "category_counts"}
    if args.summary:
        compact = {"catalog_items": len(catalog), "train_queries": len(train), "test_queries": len(test),
                   "taxonomy_paths": len(taxonomy), "checks": checks,
                   "optional_reference_files_not_present": result["optional_reference_files_not_present"]}
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    if not all(result["checks"].values()):
        raise SystemExit("One or more integrity checks failed; inspect the saved audit.")


if __name__ == "__main__":
    main()
