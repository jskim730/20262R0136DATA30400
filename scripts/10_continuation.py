"""Stage 2d: R2 / R2_FULL continuation training of D_new."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.reranker.continuation import main

if __name__ == "__main__":
    main()
