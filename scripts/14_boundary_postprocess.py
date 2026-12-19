"""Stage 3d: Top-10 boundary post-processing (QQ, same-leaf, era and review-metadata exchanges)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.postprocess.boundary_submission import main

if __name__ == "__main__":
    main()
