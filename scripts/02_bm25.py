"""Stage 1a: full-catalog BM25 rankings (k1=8, b=1) for train queries."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.retrieval.bm25_run import main

if __name__ == "__main__":
    main()
