"""Compare the Top-10 boundary loss and fixed-budget data refits."""

import argparse
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.category_graph.boundary import compare_boundary
from review_matching.category_graph.refit import export_refits, refit_models
from review_matching.dense_experiment import read_json, resolve, write_json
from review_matching.encoder_data import file_sha256
from review_matching.paths import PROJECT_ROOT, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("compare", "refit", "submit"), default="compare")
    parser.add_argument("--config", default="configs/category_graph_boundary.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--comparison-run")
    parser.add_argument("--refit-run")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    if args.action == "refit" and not args.comparison_run:
        parser.error("--comparison-run is required for refit")
    if args.action == "submit" and not args.refit_run:
        parser.error("--refit-run is required for submit")
    config = read_json(resolve(args.config))
    output = project_path("runs_dir") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    paths = [Path(__file__), *sorted((PROJECT_ROOT / "src/review_matching/category_graph").glob("*.py"))]
    sources = {}
    for path in paths:
        relative = path.resolve().relative_to(PROJECT_ROOT)
        target = output / "code" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        sources[relative.as_posix()] = file_sha256(target)
    write_json(output / "source_sha256.json", sources)
    if args.action == "compare":
        result = compare_boundary(resolve(config["reference_run"]), output, config, args.smoke)
        print("Selected on inner validation:", result["selected_on_inner"], flush=True)
        print("Outer Recall@10:", {name: run["outer"]["recall@10"] for name, run in result["variants"].items()}, flush=True)
    elif args.action == "refit":
        result = refit_models(resolve(args.comparison_run), output, args.smoke)
        print("Refit query counts:", {name: run["train_queries_with_positive"] for name, run in result["models"].items()}, flush=True)
    else:
        result = export_refits(resolve(args.refit_run), resolve(config["test_baseline_run"]), output, args.smoke)
        print("Submission files:", [run["filename"] for run in result["submissions"].values()], flush=True)


if __name__ == "__main__":
    main()
