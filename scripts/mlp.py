"""AWS entry point: frozen E5 MLP heads only. No LightGBM installation required."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.ltr_experiment import main

if __name__ == "__main__":
    main(allowed_kind="mlp")
