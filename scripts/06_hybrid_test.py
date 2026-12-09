"""Stage 1e: fit the source manifest and rank every test query with each retriever."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.retrieval.hybrid_kaggle import main

if __name__ == "__main__":
    main()
