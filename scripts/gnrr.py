"""Compare the query-induced GCN with its matched MLP."""

import argparse
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.category_graph.gnrr import run_gnrr
from review_matching.dense_experiment import read_json, resolve, write_json
from review_matching.encoder_data import file_sha256
from review_matching.paths import PROJECT_ROOT, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gnrr.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--graph-scope", choices=("anchors", "catalog"), default="anchors")
    parser.add_argument("--mlp-run", help="Reuse a completed matched MLP control")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    config = read_json(resolve(args.config))
    config.update({"graph_scope": args.graph_scope, "mlp_run": args.mlp_run})
    output = project_path("runs_dir") / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    sources = {}
    for path in [Path(__file__), *sorted((PROJECT_ROOT / "src/review_matching/category_graph").glob("*.py"))]:
        relative = path.resolve().relative_to(PROJECT_ROOT)
        snapshot = output / "code" / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, snapshot)
        sources[relative.as_posix()] = file_sha256(snapshot)
    write_json(output / "source_sha256.json", sources)
    result = run_gnrr(resolve(config["reference_run"]), output, config["ranking"], args.smoke,
                      args.graph_scope, resolve(args.mlp_run) if args.mlp_run else None)
    print({name: metrics["outer"]["recall@10"] for name, metrics in result["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main()
