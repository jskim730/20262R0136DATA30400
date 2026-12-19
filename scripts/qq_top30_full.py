"""Prepare the full QQ test plan, or score and export it on Colab."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.common.io import resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--plan", required=True)
    prepare.add_argument("--archive", required=True)
    score = commands.add_parser("score")
    score.add_argument("--plan", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--train-run", required=True)
    score.add_argument("--rotations", type=int, choices=(1, 5), default=1)
    score.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    score.add_argument("--precision", choices=("float16", "float32"), default="float16")
    score.add_argument("--cache-dir", default="cache/huggingface/hub")
    score.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        from review_matching.postprocess.query_top30_pilot import prepare
        prepare(resolve(args.plan), resolve(args.archive), full=True)
    else:
        from review_matching.postprocess.query_top30_full import score_and_export
        score_and_export(args)


if __name__ == "__main__":
    main()
