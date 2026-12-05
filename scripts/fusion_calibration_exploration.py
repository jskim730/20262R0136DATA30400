"""Compare dev-only calibration choices and export test rankings."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.fusion_calibration_exploration import main

if __name__ == "__main__":
    main()
