# Runtime environment

Local workspace utilities require Python 3.11+ and use the standard library.
Encoder experiments use `requirements-encoder.txt` (Transformers and NumPy),
with PyTorch >=2.6 supplied by the chosen GPU kernel. The setup notebook checks
PyTorch/CUDA before installing and does not replace the kernel's PyTorch.
Local CPU validation uses a project-only `.venv`; this is not an AWS validation.

BM25 retrieval is independent of the encoder environment and requires only
`requirements-bm25.txt` (NumPy). It runs on CPU with no downloads or training.
`notebooks/04_bm25_baseline.ipynb` and `scripts/bm25.py` call the same implementation.

On SageMaker, run `notebooks/00_environment_check.ipynb` in the intended kernel
before choosing Python/PyTorch/CUDA-compatible dependency versions. Package
installation must use that same interpreter and respect the provided user's
permissions. Do not assume administrator access or replace the system environment.

`runtime.local.json` and other `*.local.json`/`*.local.txt` snapshots are ignored
by Git because they can contain machine paths. After verification, record the
portable dependency versions here for reproduction. A local inspection does not
verify the AWS environment.
