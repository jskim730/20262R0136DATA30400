"""Run the category path and graph ranking comparison."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.category_graph.experiment import run_category_graph
from review_matching.dense_experiment import read_json, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/category_graph.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    result = run_category_graph(read_json(resolve(args.config)), args.run_id, args.smoke)
    print({name: scores["outer"]["recall@10"] for name, scores in result["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main()
