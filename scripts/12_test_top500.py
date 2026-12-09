"""Stage 3b: extend test candidates to Top-500 and score ranks 201-500."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.reranker.test_expansion import main

if __name__ == "__main__":
    main()
