"""Add review-memory candidates to any validated top-10 test submission."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.review_memory import main

if __name__ == "__main__":
    main()
