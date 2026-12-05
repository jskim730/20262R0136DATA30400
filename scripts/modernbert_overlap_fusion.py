"""Add sibling-review evidence to ModernBERT overlap-probe scores."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.modernbert_overlap_fusion import main

if __name__ == "__main__":
    main()
