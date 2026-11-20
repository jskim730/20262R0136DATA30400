"""Train CPU product category heads and compare them on the fixed hybrid pools."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.category_mlp import run_category_mlp
from review_matching.dense_experiment import read_json, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/category_mlp.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke", action="store_true", help="Run one epoch per variant")
    args = parser.parse_args()
    report = run_category_mlp(read_json(resolve(args.config)), args.run_id, args.smoke)
    print("Selected on validation:", report["selected_on_validation"], flush=True)


if __name__ == "__main__":
    main()
