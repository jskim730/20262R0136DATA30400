"""JSON, hashing and atomic file helpers shared by every stage."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .paths import PROJECT_ROOT


def save_checkpoint(path, value):
    import torch  # Lazy: numpy-only post-processing imports this module on machines without PyTorch.

    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check_hashes(folder, expected):
    for name, digest in expected.items():
        if file_sha256(folder / name) != digest:
            raise ValueError("Artifact hash mismatch: " + name)


def file_sha256(path):
    # Streaming SHA-256 also works in the SageMaker Python 3.10 GPU kernel.
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_npz(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def save_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    write_json(temporary, value)
    temporary.replace(path)


def verify_originals():
    manifest_path = PROJECT_ROOT / "data/source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    verified = 0
    for entry in manifest["files"]:
        path = (PROJECT_ROOT / entry["path"]).resolve()
        if not entry["path"].startswith("data/raw/") and not path.exists():
            continue  # Course reference files are not pipeline inputs; check them only when present.
        if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise ValueError("Supplied original failed manifest verification")
        verified += 1
    return verified


def write_json(path, value):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
