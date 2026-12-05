"""Run the Stage 2 test candidate expansion from the project root."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.stage2_test_expansion import main

if __name__ == "__main__":
    main()
