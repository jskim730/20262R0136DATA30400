"""Run the document-expansion experiment from the project root."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.document_expansion import main

if __name__ == "__main__":
    main()
