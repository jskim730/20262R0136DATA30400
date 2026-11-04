# Runtime environment

Local workspace utilities require Python 3.10+ and use the standard library.
Encoder experiments use `requirements-encoder.txt` (Transformers and NumPy),
with PyTorch >=2.6 supplied by the chosen GPU kernel. The setup notebook checks
PyTorch/CUDA before installing and does not replace the kernel's PyTorch.
The new self-contained `notebooks/03_e5_large_embeddings.ipynb` performs this setup,
then GPU smoke/full encoding using `encoder_gpu.json`. Native BF16 is preferred
on L4; token pooling, normalization and stored embeddings remain FP32. SDPA uses
the supplied PyTorch, with no additional FlashAttention package. Actual CUDA
batch/throughput/VRAM validation occurs on AWS, not in local CPU tests.
Local CPU validation uses a project-only `.venv`; this is not an AWS validation.

AWS MLP uses `requirements-mlp.txt` (NumPy; no LightGBM) with the kernel's
CUDA PyTorch >=2.6 retained. Local LambdaMART uses `requirements-lambdamart.txt`
(LightGBM 4.6.0 plus NumPy and the existing CPU PyTorch). LambdaMART runs on CPU;
MLP heads support CUDA AMP and measured microbatch selection.
`notebooks/05_ltr_experiments.ipynb` checks the current GPU before full runs.
See `docs/LTR_실험과_AWS_실행.md`; CPU smoke tests do not validate GPU throughput.
`requirements-ltr.txt` is retained for the older combined workflow.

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

The user's 2026-11-03 notebook 00 output reports Python 3.10.20,
PyTorch 2.10.0+cu128 and an NVIDIA L4 with CUDA available. Transformers was
not installed at that point. File hashing and the setup version check support
this Python 3.10 kernel; keep its existing CUDA PyTorch. Dependency installation
and actual encoder inference still require verification in notebooks 02 and 03.

Exact raw-to-processed generation uses Python 3.12 / Unicode 15.0.0 with
`requirements-preprocessing.txt`. This is separate from the supported Python
3.10+ training kernel. Generate the canonical dataset in the pinned environment
(or transfer its complete verified directory) before running BM25/encoder/LTR.
`python scripts/preprocess.py --download-tokenizer` prepares only the five
revision/hash-pinned tokenizer files; review contents are never transmitted.
Loading existing canonical data does not require the preprocessing packages.
