"""Stage 1d: development rankings for the dense + BM25 hybrid."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.retrieval.hybrid import main

if __name__ == "__main__":
    main()
