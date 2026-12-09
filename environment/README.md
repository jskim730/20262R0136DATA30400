# Environment

- `requirements.txt`: every stage of the pipeline (Python 3.12 verified, 3.10+ supported).
  Install a PyTorch ≥ 2.6 build for the target CPU/CUDA platform first; it is not pinned here.
- `requirements-preprocessing.txt`: byte-exact regeneration of `data/processed/` (Python 3.12,
  Unicode 15.0.0). Loading the existing processed data does not need it.

`*.local.json` files are machine-specific snapshots and are ignored by Git.
