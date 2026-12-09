"""The canonical processed-data contract, independent of model code."""

import hashlib
import json

from ..common.paths import project_path, PROJECT_ROOT


def preprocessing_config():
    return json.loads((PROJECT_ROOT / "configs/preprocessing.json").read_text(encoding="utf-8"))


def policy_fingerprint(config):
    rules = {key:config[key] for key in ("policy_name","raw_manifest_sha256","expected_output_sha256",
                                        "expected_runtime","basic_cleaning","catalog_cleaning","tokenizer_cleaning")}
    rules["tokenizer_cleaning"] = {k:v for k,v in rules["tokenizer_cleaning"].items()
                                    if k not in ("tokenizer_dir","batch_size")}
    return hashlib.sha256(json.dumps(rules,ensure_ascii=False,sort_keys=True).encode("utf-8")).hexdigest()


def data_configuration():
    config = preprocessing_config()
    return {"policy_name":config["policy_name"],"policy_sha256":policy_fingerprint(config),
            "directory":str(project_path("data_dir")),"expected_output_sha256":config["expected_output_sha256"]}
