"""Evaluate frozen rerankers on the existing Contriever hybrid validation candidates."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.reranker_zero_shot import main

if __name__ == "__main__":
    main()
