"""Verified canonical inputs; explicit derived overrides remain hash-pinned."""

import json
from pathlib import Path

from ..common.io import file_sha256
from ..common.paths import project_path, PROJECT_ROOT
from .contract import policy_fingerprint, preprocessing_config
from .loading import load_raw_source, validate_rows
from .preprocessing import validate_preservation


class ProcessedSource:
    def __init__(self,directory=None,manifest_sha256=None):
        default = directory is None
        if default and manifest_sha256 is not None:
            raise ValueError("A manifest override requires a directory")
        if not default and manifest_sha256 is None:
            raise ValueError("Explicit processed input requires a pinned manifest hash")
        path = project_path("data_dir") if default else Path(directory)
        self.directory = (PROJECT_ROOT / path).resolve()
        manifest_path = self.directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("Processed dataset missing; run scripts/01_preprocess.py first. DATA_DIR must point to processed data, RAW_DATA_DIR to originals.")
        actual = file_sha256(manifest_path)
        if manifest_sha256 is not None and actual != manifest_sha256:
            raise ValueError("Processed manifest hash mismatch")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        config = preprocessing_config()
        if self.manifest.get("schema_version") != 1 or self.manifest.get("policy_name") != config["policy_name"]:
            raise ValueError("Unsupported data policy; regenerate with scripts/01_preprocess.py")
        entries = self.manifest["files"]
        names = {name+".json" for name in ("catalog","train_gold","test_queries")}
        if len(entries) != 3 or {e["path"] for e in entries} != names:
            raise ValueError("Manifest must name exactly the three datasets")
        if default:
            if self.manifest.get("policy_sha256") != policy_fingerprint(config):
                raise ValueError("Processed rules differ from configs/preprocessing.json; regenerate the dataset")
            if any(e["sha256"] != config["expected_output_sha256"][e["path"]] for e in entries):
                raise ValueError("Canonical dataset hashes differ from the frozen contract")
        self.entries = {e["path"]:e for e in entries}
        self.provenance = {"directory":str(self.directory),"manifest_sha256":actual,
                           "policy_name":config["policy_name"],"manifest":self.manifest}

    def __call__(self,name):
        if name+".json" not in self.entries:
            raise ValueError("Unsupported processed dataset")
        entry = self.entries[name+".json"]
        path = self.directory / entry["path"]
        digest = file_sha256(path)
        if path.stat().st_size != entry["bytes"] or digest != entry["sha256"]:
            raise ValueError("Processed dataset hash/size mismatch: "+name)
        original,raw_digest = load_raw_source(name)
        if raw_digest != entry["source_sha256"]:
            raise ValueError("Processed/raw provenance mismatch: "+name)
        rows = json.loads(path.read_text(encoding="utf-8"))
        validate_rows(rows,name)
        if len(rows) != entry["rows"]:
            raise ValueError("Processed row count mismatch")
        validate_preservation(original,rows,name)
        return rows,digest
