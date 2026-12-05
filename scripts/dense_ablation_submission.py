"""Entry point for Stage 1 ablation Kaggle CSV generation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.dense_ablation_submission import main

if __name__ == "__main__":
    main()
