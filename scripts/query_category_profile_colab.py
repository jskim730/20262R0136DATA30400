"""Short supervised-query throughput/VRAM probe, without training checkpoints."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review_matching import category_hierarchy as cp
from review_matching.query_category_ssl import QueryCategoryInputs
from review_matching.query_category_profile import profile_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("profile",))
    parser.add_argument("--bundle", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache/huggingface")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--reserve-gib", type=float, default=1.)
    args = parser.parse_args()
    def resolve(path):
        return path if path.is_absolute() else ROOT / path
    result = profile_settings(QueryCategoryInputs(resolve(args.bundle)), cp.read_json(resolve(args.config)),
                              resolve(args.output), resolve(args.cache_dir), args.device, args.updates,
                              reserve_gib=args.reserve_gib)
    print("PROFILE selected:", result["selected"], flush=True)
    if result["selected_config"]:
        print("PROFILE config:", result["selected_config"], flush=True)
    else:
        raise SystemExit("No candidate passed; inspect the profile report before starting full training")


if __name__ == "__main__":
    main()
