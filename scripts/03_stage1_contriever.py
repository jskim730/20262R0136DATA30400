"""Stage 1b: train the Contriever + LoRA MaxSim bi-encoder."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.retrieval.stage1_training import main

if __name__ == "__main__":
    main()
