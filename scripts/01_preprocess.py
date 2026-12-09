"""Stage 0: verify the supplied originals and build the processed dataset."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.data.pipeline import main

if __name__ == "__main__":
    main()
