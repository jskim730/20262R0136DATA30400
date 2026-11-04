"""Create or verify the canonical processed dataset from supplied originals."""

from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from review_matching.preprocessing_pipeline import main


if __name__ == "__main__":
    main()
