"""Local input validation and serialization. Never log review contents."""

import hashlib
import json
from pathlib import Path

from .paths import PROJECT_ROOT, project_path


def file_sha256(path):
    # Streaming SHA-256 also works in the SageMaker Python 3.10 GPU kernel.
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_raw_source(name):
    """Verify the full original before reading, including on limited smoke runs."""
    allowed = {"catalog", "train_gold", "test_queries"}
    if name not in allowed:
        raise ValueError("Unsupported input dataset")
    path = project_path("raw_data_dir") / (name + ".json")
    manifest = json.loads((PROJECT_ROOT / "data/source_manifest.json").read_text(encoding="utf-8-sig"))
    entry = next(e for e in manifest["files"] if Path(e["path"]).name == path.name)
    digest = file_sha256(path)
    if path.stat().st_size != entry["bytes"] or digest != entry["sha256"]:
        raise ValueError("Source does not match data/source_manifest.json: " + name)
    rows = json.loads(path.read_text(encoding="utf-8"))
    validate_rows(rows, name)
    return rows, digest


def load_source(name):
    """Model/retrieval default: verified canonical processed data, never raw fallback."""
    from .processed_data import ProcessedSource
    return ProcessedSource()(name)


def validate_rows(rows, name):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Input must be a nonempty list")
    id_key = "item_id" if name == "catalog" else "query_id"
    ids = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get(id_key), str):
            raise ValueError(f"Invalid ID at row {index}")
        ids.append(row[id_key])
        if name == "catalog":
            if any(not isinstance(row.get(f), str) for f in ("title", "store", "features", "description")):
                raise ValueError(f"Invalid catalog fields at row {index}")
        else:
            reviews = row.get("reviews")
            if not isinstance(reviews, list) or len(reviews) != 5:
                raise ValueError(f"Expected five reviews at row {index}")
            if any(not isinstance(r, dict) or not isinstance(r.get("text"), str)
                   or not r["text"].strip() for r in reviews):
                raise ValueError(f"Invalid review text at row {index}")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate input IDs")


def product_text(row, fields):
    # Keep nonempty fields in configured order; no inferred or generated facts.
    return "\n".join(f"{field}: {row[field].strip()}" for field in fields if row[field].strip())


def query_texts(rows, mode, separator="\n\n"):
    """per_review flatten order: query-major, then original review order 0..4."""
    if mode == "per_review":
        return [r["text"] for row in rows for r in row["reviews"]]
    if mode == "concat":
        return [separator.join(r["text"] for r in row["reviews"]) for row in rows]
    raise ValueError("query_mode must be per_review or concat")
