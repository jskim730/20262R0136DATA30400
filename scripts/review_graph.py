"""Run the review-neighbor candidate and fixed-pool experiments."""

import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.review_graph import main

if __name__ == "__main__":
    main()
