"""Write a Kaggle submission with sibling-review evidence on the column-normalized ModernBERT ranking."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.overlap_submission import main

if __name__ == "__main__":
    main()
