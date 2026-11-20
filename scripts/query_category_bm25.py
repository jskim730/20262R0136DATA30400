"""Run the local query-category BM25 oracle/prediction diagnostic."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from review_matching.dense_experiment import read_json
from review_matching.query_category_bm25 import run_query_category_bm25


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/query_category_bm25.json")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    report = run_query_category_bm25(read_json(config_path), args.run_id)
    print(f"Baseline evaluation R@10: {report['metrics']['evaluation']['baseline']['recall@10']:.3%}")
    for source, result in report["selected_evaluation"].items():
        print(f"{source}: {result['method']} | evaluation R@10 {result['metrics']['recall@10']:.3%}")


if __name__ == "__main__":
    main()
