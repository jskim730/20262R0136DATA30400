"""Entry point for the BM25 graph feature x LambdaMART objective comparison."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.bm25_graph_ltr import main

if __name__ == "__main__":
    main()
