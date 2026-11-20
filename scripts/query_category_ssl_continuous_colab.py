"""Verify, continue or export a query classifier with continuous SSL."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_matching import category_hierarchy as cp
from review_matching import query_category_ssl as qc
from review_matching import query_category_ssl_continuous as continuous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "train", "label", "extend"))
    parser.add_argument("--bundle", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, help="Training config, or runtime overrides for extend")
    parser.add_argument("--initial-run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache/huggingface")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    def resolve(path):
        return path if path.is_absolute() else ROOT / path
    data = qc.QueryCategoryInputs(resolve(args.bundle))
    if args.action == "extend":
        if args.initial_run is None or args.output is None or args.smoke or args.resume:
            parser.error("extend requires --initial-run and --output for a new full-data branch")
        overrides = cp.read_json(resolve(args.config)) if args.config else None
        result = continuous.extend_early_stopped_run(
            data, resolve(args.initial_run), resolve(args.output), args.device, overrides)
        print(f"Prepared extension after epoch {result['epoch']} | best epoch {result['best_epoch']} | "
              f"start LR {result['lr']}", flush=True)
        return
    if args.action == "label":
        if args.output is None:
            parser.error("--output is required")
        print(qc.export_predictions(data, resolve(args.output), resolve(args.cache_dir), args.device))
        return
    config_path = data.root / "configs/query_category_ssl_continuous_roberta.json"
    if args.action == "train" and args.resume and args.output is not None:
        config_path = resolve(args.output) / "config.json"
    config = cp.read_json(resolve(args.config) if args.config else config_path)
    if args.smoke:
        config = continuous.smoke_config(config)
    continuous.validate_config(config)
    print(f"Verified review-only bundle: {len(data.queries)} queries; split "
          f"{ {k: len(v) for k, v in data.split.items()} }", flush=True)
    if args.action == "verify":
        if args.initial_run is not None:
            source = continuous.inspect_initial_run(data, config, resolve(args.initial_run))
            print(f"Initial checkpoint verified: {source['selected_stage']} "
                  f"Top-1 {source['reported_validation']['top1']:.2%} "
                  f"SHA256 {source['checkpoint_sha256']}", flush=True)
        return
    if args.output is None or (args.initial_run is None and not args.resume):
        parser.error("train requires --output and --initial-run (initial run may be omitted for resume)")
    summary = continuous.train(data, config, resolve(args.output), resolve(args.cache_dir),
                               resolve(args.initial_run) if args.initial_run else None,
                               args.device, args.smoke, args.resume)
    print(f"Completed: {summary['stop_reason']} | best epoch {summary['best_epoch']} | "
          f"Top-1 {summary['validation']['top1']:.2%}, Top-3 {summary['validation']['top3']:.2%}", flush=True)


if __name__ == "__main__":
    main()
