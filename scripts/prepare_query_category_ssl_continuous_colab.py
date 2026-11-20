"""Build a small continuous-SSL patch that reuses the existing verified input ZIP."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from review_matching import category_hierarchy as cp
from review_matching.query_category_ssl_continuous import validate_config


def build_patch(output, input_zip):
    output, input_zip = Path(output), Path(input_zip)
    if output.exists():
        raise FileExistsError(f"Patch already exists: {output}")
    validate_config(cp.read_json(ROOT / "configs/query_category_ssl_continuous_roberta.json"))
    originals = cp.read_json(ROOT / "data/source_manifest.json")
    for entry in originals["files"]:
        path = ROOT / entry["path"]
        if path.stat().st_size != entry["bytes"] or cp.sha256(path) != entry["sha256"]:
            raise ValueError("Supplied original changed: " + entry["path"])
    with ZipFile(input_zip) as archive:
        if archive.testzip() is not None:
            raise ValueError("Input ZIP CRC failed")
        manifest_bytes = archive.read("input_manifest.json")
        manifest = json.loads(manifest_bytes)
        for name, expected in manifest["sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError("Input bundle content changed: " + name)
        if manifest["supplied_source_manifest_sha256"] != cp.sha256(ROOT / "data/source_manifest.json"):
            raise ValueError("Source manifest changed")
        processed = cp.read_json(ROOT / "data/processed/manifest.json")
        for entry in processed["files"]:
            name = Path(entry["path"]).stem
            if cp.sha256(ROOT / "data/processed" / entry["path"]) != manifest["sources"][name]:
                raise ValueError("Canonical processed source changed: " + name)
        base_code = {name: manifest["sha256"][name] for name in (
            "src/review_matching/query_category_ssl.py", "src/review_matching/category_hierarchy.py")}
        if any(cp.sha256(ROOT / name) != expected for name, expected in base_code.items()):
            raise ValueError("Baseline runtime differs from the original bundle")
    files = {name: ROOT / name for name in (
        "src/review_matching/query_category_ssl_continuous.py",
        "scripts/query_category_ssl_continuous_colab.py",
        "scripts/prepare_query_category_ssl_continuous_colab.py",
        "configs/query_category_ssl_continuous_roberta.json",
        "configs/query_category_ssl_continuous_titan_xp.json",
        "docs/Query_category_SSL_continuous_Colab.md",
        "notebooks/13_query_category_roberta_continuous_ssl_colab.ipynb")}
    patch = {"schema_version": "query-category-continuous-patch-v1",
             "required_input_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
             "required_base_code_sha256": base_code,
             "sha256": {name: cp.sha256(path) for name, path in files.items()},
             "scope": "Additional runtime only; no reviews, weights, or changes to the original bundle runtime."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        cp.write_json(stage / "continuous_patch_manifest.json", patch)
        archive_path = stage / "patch.zip"
        with ZipFile(archive_path, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            archive.write(stage / "continuous_patch_manifest.json", "continuous_patch_manifest.json")
            for name, path in sorted(files.items()):
                archive.write(path, name)
        with ZipFile(archive_path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Patch CRC failed")
            for name, expected in patch["sha256"].items():
                if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                    raise ValueError("Patch hash mismatch")
        archive_path.rename(output)
    receipt = {"patch": str(output.resolve()), "bytes": output.stat().st_size,
               "archive_sha256": cp.sha256(output), "input_zip_sha256": cp.sha256(input_zip), **patch}
    cp.write_json(output.with_suffix(".receipt.json"), receipt)
    print(f"Built {output} | {receipt['bytes']:,} bytes | SHA256 {receipt['archive_sha256']}")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/query_category_ssl_continuous_patch.zip")
    parser.add_argument("--input-zip", type=Path, default=ROOT / "runs/query_category_ssl_colab_upload.zip")
    args = parser.parse_args()
    build_patch(args.output if args.output.is_absolute() else ROOT / args.output,
                args.input_zip if args.input_zip.is_absolute() else ROOT / args.input_zip)
