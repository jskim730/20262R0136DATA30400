"""Adapt R2 to same-leaf pairs and score the packet with both models (torchrun, GPU)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.reranker.same_leaf_kaggle import main

if __name__ == "__main__":
    main()
