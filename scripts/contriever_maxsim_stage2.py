"""Entry point for Contriever MaxSim and BM25 Stage 2 training."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.contriever_stage2_training import main

if __name__ == "__main__":
    main()
