"""Record new artifact hashes in configs/ after a retrained stage (used by run_all.sh full)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_matching.common.repin import main

if __name__ == "__main__":
    main()
