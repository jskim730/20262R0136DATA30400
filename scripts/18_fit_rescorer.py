"""Fit the stage 14 Top-30 rescorer on the development split and export its test CSV (configs/unified_rescorer.json)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.analysis.unified_rescorer import main

if __name__ == "__main__":
    main()
