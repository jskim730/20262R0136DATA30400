"""Build the same-leaf Top-30 packet scored by the original and the adapted R2."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.reranker.same_leaf_kaggle_prepare import main

if __name__ == "__main__":
    main()
