"""Thin entry point for staged BM25 improvement experiments."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.bm25_tuning import main

if __name__ == "__main__":
    main()
