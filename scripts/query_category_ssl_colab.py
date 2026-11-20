"""Review-only query category training, SSL, and prediction export."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_matching import category_hierarchy as cp
from review_matching.query_category_ssl import (QueryCategoryInputs, export_predictions,
                                                run_experiment, validate_config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "train", "label"))
    parser.add_argument("--bundle", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache/huggingface")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--supervised-only", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--ssl-epochs", type=int)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--evaluation-batch", type=int)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--confidence-threshold", type=float)
    args = parser.parse_args()
    def resolve(path):
        return path if path.is_absolute() else ROOT / path
    data = QueryCategoryInputs(resolve(args.bundle))
    config = cp.read_json(resolve(args.config) if args.config else data.root / "configs/query_category_ssl_colab.json")
    for key in ("epochs", "microbatch", "evaluation_batch"):
        if getattr(args, key) is not None:
            config["training"][key] = getattr(args, key)
    if args.ssl_epochs is not None:
        config["ssl"]["epochs"] = args.ssl_epochs
    if args.confidence_threshold is not None:
        config["ssl"]["confidence_threshold"] = args.confidence_threshold
    if args.max_length is not None:
        config["model"]["max_length"] = args.max_length
    if args.supervised_only:
        config["ssl"]["enabled"] = False
    validate_config(config)
    print(f"Verified queries {len(data.queries):,}, taxonomy {data.taxonomy.sizes}, "
          f"splits { {k: len(v) for k, v in data.split.items()} }; review-only inputs", flush=True)
    if args.action != "verify" and args.output is None:
        parser.error("--output is required for train/label")
    if args.action == "train":
        summary = run_experiment(data, config, resolve(args.output), resolve(args.cache_dir),
                                 args.device, args.smoke, args.resume)
        print(f"Selected {summary['selected_stage']}: validation full-path Top-1 {summary['validation']['top1']:.2%}, "
              f"Top-3 {summary['validation']['top3']:.2%}", flush=True)
    elif args.action == "label":
        print(export_predictions(data, resolve(args.output), resolve(args.cache_dir), args.device), flush=True)


if __name__ == "__main__":
    main()
