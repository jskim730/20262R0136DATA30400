"""Portable OOF references for comparisons across local CPU and AWS runs."""
from pathlib import Path
import numpy as np

from .dense import paired_comparison
from .dense_experiment import check_hashes, read_json, resolve, write_json
from .encoder_data import file_sha256
from .ltr_data import metrics


POOL_FILES = ("query_ids.json", "catalog_ids.json", "gold.npy", "offsets.npy", "candidates.bin")


def export_reference(cv_path, destination):
    cv, destination = resolve(cv_path), resolve(destination)
    report = read_json(cv / "summary.json")
    if report["status"] != "complete":
        raise ValueError("Completed CV required")
    check_hashes(cv, report["artifact_sha256"])
    cache = read_json(Path(report["cache"]) / "summary.json")
    if not cache["full"] or any(not r["full_oof"] for r in report["results"].values()):
        raise ValueError("Full-data OOF reference required")
    variants = {}
    arrays = {}
    queries = None
    for name, result in report["results"].items():
        with np.load(cv / (name + "_oof.npz"), allow_pickle=False) as saved:
            if queries is not None and not np.array_equal(queries, saved["queries"]):
                raise ValueError("Misaligned reference variants")
            queries = saved["queries"].copy()
            arrays[name] = saved["ranks"].copy()
        variants[name] = result["metrics"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    array_path = destination.with_suffix(".npz")
    if destination.exists() or array_path.exists():
        raise FileExistsError("Reference output already exists")
    np.savez_compressed(array_path, queries=queries, **arrays)
    result = {"kind": "ltr_oof_reference", "source_cv": cv.name,
              "source_cv_summary_sha256": file_sha256(cv / "summary.json"),
              "arrays": array_path.name, "arrays_sha256": file_sha256(array_path),
              "cache_signature": report["cache_signature"],
              "pool_sha256": {name: cache["artifact_sha256"][name] for name in POOL_FILES},
              "splits": read_json(cv / "splits.json"), "variants": variants,
              "scope": report["evaluation"]}
    write_json(destination, result)
    return destination


def compare_reference(cv_path, reference_path):
    cv, reference_path = resolve(cv_path), resolve(reference_path)
    report = read_json(cv / "summary.json")
    reference = read_json(reference_path)
    if report["status"] != "complete" or reference["kind"] != "ltr_oof_reference":
        raise ValueError("Completed CV and an OOF reference required")
    check_hashes(cv, report["artifact_sha256"])
    cache = read_json(Path(report["cache"]) / "summary.json")
    if (report["cache_signature"] != reference["cache_signature"]
            or read_json(cv / "splits.json") != reference["splits"]
            or {name: cache["artifact_sha256"][name] for name in POOL_FILES} != reference["pool_sha256"]):
        raise ValueError("Reference candidates/splits differ; reuse the local CPU candidate cache for a controlled comparison")
    array_path = reference_path.parent / reference["arrays"]
    if file_sha256(array_path) != reference["arrays_sha256"]:
        raise ValueError("Reference array hash mismatch")
    config = read_json(cv / "config.json")
    results = {}
    with np.load(array_path, allow_pickle=False) as base:
        for name, result in report["results"].items():
            if not result["full_oof"]:
                continue
            with np.load(cv / (name + "_oof.npz"), allow_pickle=False) as challenger:
                if not np.array_equal(challenger["queries"], base["queries"]):
                    raise ValueError("OOF query order mismatch")
                results[name] = {"metrics": metrics(challenger["ranks"])}
                for variant in reference["variants"]:
                    results[name]["vs_" + variant] = paired_comparison(challenger["ranks"], base[variant], config["seed"], config["bootstrap_samples"])
    # Keep sealed CV artifacts unchanged; comparison is a separate report.
    return {"reference_sha256": file_sha256(reference_path), "cv_summary_sha256": file_sha256(cv / "summary.json"),
            "same_candidate_pool": True, "same_splits": True, "results": results}
