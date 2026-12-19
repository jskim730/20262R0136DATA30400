"""Train and score the query-to-reference (QQ) ModernBERT reranker on two GPUs (torchrun)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.reranker.qq_boundary_kaggle import main

if __name__ == "__main__":
    main()
