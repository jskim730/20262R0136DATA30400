"""Export R2_FULL test rankings with the R2 proxy dev fit from the project root."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.full_data_export import main

if __name__ == "__main__":
    main()
