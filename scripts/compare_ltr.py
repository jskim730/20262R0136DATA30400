"""Export local OOF ranks or compare an AWS MLP run with them."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.ltr_comparison import export_reference, compare_reference
from review_matching.dense_experiment import resolve, write_json

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["export", "compare"])
    parser.add_argument("--cv-run", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.command == "export":
        print(export_reference(args.cv_run, args.reference))
    else:
        if not args.output:
            parser.error("compare requires --output outside the sealed CV run")
        path = resolve(args.output)
        if path.exists():
            raise FileExistsError(path)
        write_json(path, compare_reference(args.cv_run, args.reference))
        print(path)

if __name__ == "__main__":
    main()
