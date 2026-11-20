"""Run the ColBERTv2 length and chunking comparison."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.colbert_length_eval import main

if __name__ == "__main__":
    main()
