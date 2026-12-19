from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.postprocess.query_top30_pilot import main

if __name__ == "__main__":
    main()

