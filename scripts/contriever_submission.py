"""Entry point for full-test Contriever submissions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.contriever_submission import main

if __name__ == "__main__":
    main()
