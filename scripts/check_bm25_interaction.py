"""Run the controlled k1/b comparison and aggregate diagnostics."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from review_matching.bm25_interaction import main
if __name__=="__main__":
    main()
