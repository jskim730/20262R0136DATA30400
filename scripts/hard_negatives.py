"""Build/verify stage-two pools using the shared implementation, without training."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.dense_experiment import read_json, resolve
from review_matching.hard_negatives import HardNegativePool, build_pools


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "verify"])
    parser.add_argument("--config", default="configs/hard_negative_stage2.json")
    args = parser.parse_args()
    config = read_json(resolve(args.config))
    if args.action == "build":
        result = build_pools(config)
    else:
        with HardNegativePool(resolve(config["output_dir"])) as pool:
            result = pool.verify()
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
