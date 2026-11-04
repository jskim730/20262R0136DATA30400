"""Evaluate frozen E5 review aggregations against the full catalog."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.dense_experiment import main

if __name__ == "__main__":
    main()
