"""Export the pre-registered capacitated Sinkhorn ranking for R2_FULL."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.sinkhorn_assignment import main

if __name__ == "__main__":
    main()
