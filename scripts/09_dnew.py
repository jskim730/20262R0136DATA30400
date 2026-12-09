"""Stage 2c: candidate snapshots, D_new training and D_new scoring."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.reranker.expansion import main

if __name__ == "__main__":
    main()
