"""Same workflow as notebooks/06_e5_large_lora.ipynb."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.dense_experiment import read_json, resolve
from review_matching.lora_data import prepare_training
from review_matching.lora_training import evaluate_outer, export_embeddings, run_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "train", "evaluate", "export"])
    parser.add_argument("--config", default="configs/lora_e5_large.json")
    parser.add_argument("--run-id")
    parser.add_argument("--export-id")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--category-head-init-dir", help="Pretraining folder for a fresh category run")
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare_training(read_json(resolve(args.config)))
    else:
        if not args.run_id:
            parser.error("--run-id is required")
        if args.action == "train":
            result = run_training(read_json(resolve(args.config)), args.run_id,
                                  smoke=not args.full, resume=args.resume,
                                  category_head_init_dir=args.category_head_init_dir)
        elif args.action == "evaluate":
            result = evaluate_outer(args.run_id)
        else:
            if not args.export_id:
                parser.error("--export-id is required")
            result = export_embeddings(args.run_id, args.export_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
