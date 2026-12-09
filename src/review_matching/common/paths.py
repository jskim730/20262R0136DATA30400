"""Resolve project paths independently of the working directory and OS."""

import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_project_config():
    return json.loads((PROJECT_ROOT / "configs" / "project.json").read_text(encoding="utf-8"))


def project_path(name):
    overrides = {"data_dir": "DATA_DIR", "raw_data_dir":"RAW_DATA_DIR", "runs_dir": "RUNS_DIR"}
    config = load_project_config()
    configured = config["paths"][name]
    value = os.environ.get(overrides.get(name, ""), configured)
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
