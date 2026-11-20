"""Package verified review-only 18k/2k inputs and unlabeled queries for Colab SSL."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_matching import category_hierarchy as cp
from review_matching.encoder_data import load_source
from review_matching.lora_data import load_training_sources
from review_matching.query_category_ssl import QueryCategoryInputs, validate_config


def build_upload(output, config_path):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Upload exists: {output}")
    config = cp.read_json(config_path)
    validate_config(config)
    catalog, labeled, tree, gold, hashes = load_training_sources()
    unlabeled, hashes["test_queries"] = load_source("test_queries")
    if len(np.unique(gold)) != len(labeled):
        raise ValueError("Expected one labeled query per product for a product-disjoint split")
    del catalog, gold
    taxonomy = cp.PathTaxonomy(tree.paths)
    labels = taxonomy.leaf_ids([q["category_path"] for q in labeled])
    split = cp.stratified_split(labels, config["split"]["validation_count"], config["split"]["seed"])
    split["unlabeled"] = list(range(len(labeled), len(labeled) + len(unlabeled)))
    # This representation is the only text available to the classifier. Gold
    # metadata stays in labels.json and cannot accidentally enter tokenization.
    queries = [{"query_id": q["query_id"], "reviews": [r["text"] for r in q["reviews"]]}
               for q in labeled + unlabeled]
    signatures = [cp.digest(sorted(q["reviews"])) for q in queries]
    groups = {key: {signatures[i] for i in ids} for key, ids in split.items()}
    if any(groups[a] & groups[b] for a, b in (("train", "valid"), ("train", "unlabeled"), ("valid", "unlabeled"))):
        raise ValueError("Identical five-review query occurs in different partitions")
    inputs = {"queries.json": queries, "labels.json": labels.tolist(), "splits.json": split,
              "taxonomy.json": {"paths": taxonomy.paths, "classes_per_depth": taxonomy.sizes}}
    files = {name: ROOT / name for name in (
        "src/review_matching/__init__.py", "src/review_matching/category_hierarchy.py",
        "src/review_matching/query_category_ssl.py", "scripts/query_category_ssl_colab.py",
        "environment/requirements-query-category-ssl-colab.txt", "docs/Query_category_SSL_Colab.md")}
    files["configs/query_category_ssl_colab.json"] = Path(config_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        (stage / "input").mkdir()
        for name, value in inputs.items():
            path = stage / "input" / name
            cp.write_json(path, value)
            files[f"input/{name}"] = path
        manifest = {"schema_version": "query-category-ssl-v1", "query_count": len(queries),
                    "labeled_count": len(labels), "split_sizes": {k: len(v) for k, v in split.items()},
                    "split_settings": config["split"], "sources": hashes,
                    "supplied_source_manifest_sha256": cp.sha256(ROOT / "data/source_manifest.json"),
                    "input_fields": ["reviews.text"], "initialization": config["model"],
                    "scope": "Fresh 18k/2k classifier development split. Test queries used without labels for SSL. "
                             "Not the previous retriever's held-out split; no independent final score.",
                    "sha256": {name: cp.sha256(path) for name, path in files.items()}}
        cp.write_json(stage / "input_manifest.json", manifest)
        files["input_manifest.json"] = stage / "input_manifest.json"
        archive_path = stage / "upload.zip"
        with ZipFile(archive_path, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name, path in sorted(files.items()):
                archive.write(path, name)
        with ZipFile(archive_path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Upload CRC failed")
            archive.extractall(stage / "verify")
        checked = QueryCategoryInputs(stage / "verify")
        np.testing.assert_array_equal(checked.labels, labels)
        for key in split:
            np.testing.assert_array_equal(checked.split[key], split[key])
        archive_path.rename(output)
    receipt = {"upload": str(output), "bytes": output.stat().st_size, "sha256": cp.sha256(output),
               "query_count": len(queries), "split_sizes": manifest["split_sizes"],
               "classes_per_depth": taxonomy.sizes, "source_hashes": hashes,
               "per_class_counts": {key: {"min": int(np.bincount(labels[ids], minlength=taxonomy.sizes[-1]).min()),
                                          "max": int(np.bincount(labels[ids], minlength=taxonomy.sizes[-1]).max())}
                                    for key, ids in split.items() if key != "unlabeled"},
               "input_manifest_sha256": checked.identity, "query_metadata_excluded": True,
               "duplicate_query_signatures_between_partitions": 0}
    cp.write_json(output.with_suffix(".receipt.json"), receipt)
    print(f"Built {output} | {receipt['bytes']:,} bytes | SHA256 {receipt['sha256']}", flush=True)
    print(f"Verified split {receipt['split_sizes']} | taxonomy {taxonomy.sizes}", flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/query_category_ssl_colab_upload.zip")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/query_category_ssl_colab.json")
    args = parser.parse_args()
    build_upload(args.output if args.output.is_absolute() else ROOT / args.output,
                 args.config if args.config.is_absolute() else ROOT / args.config)


if __name__ == "__main__":
    main()
