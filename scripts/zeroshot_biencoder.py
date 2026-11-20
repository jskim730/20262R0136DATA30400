"""Evaluate frozen MS MARCO bi-encoders on the canonical review-to-product task."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.zeroshot_biencoder import main

if __name__ == "__main__":
    main()
