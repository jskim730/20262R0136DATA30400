"""Train the Contriever category head whose product head predicts root categories in stage 14 (GPU)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.legacy.contriever_category_head import main

if __name__ == "__main__":
    main()
