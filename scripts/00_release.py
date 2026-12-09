"""Download and verify the GitHub Release bundles (data, run inputs, checkpoints)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.common.release import main

if __name__ == "__main__":
    main()
