"""Extend the validated one-rotation QQ cache using two Kaggle GPUs."""

import argparse
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.postprocess.query_top30_parallel import score_parallel


def interrupt_run(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-run", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help=argparse.SUPPRESS)
    parser.add_argument("--precision", choices=("float16", "float32"), default="float16", help=argparse.SUPPRESS)
    parser.set_defaults(workers=2)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupt_run)
    score_parallel(args)


if __name__ == "__main__":
    main()
