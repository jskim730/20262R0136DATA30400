"""Compare the two remaining uniform top-m review score aggregations."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.dense_topm import main

if __name__ == "__main__":
    main()
