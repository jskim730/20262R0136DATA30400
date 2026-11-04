"""Generate a validated CSV from frozen dense vectors; does not upload it."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.dense_submission import main

if __name__ == "__main__":
    main()
