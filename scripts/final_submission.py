"""Run the final DATA304 submission pipeline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.final_submission import main

if __name__ == "__main__":
    main()
