# Execution entry points

All model/retrieval/training entry points load `data/processed/` by default.
Shared implementation lives in `src/review_matching/`; paths resolve from the
project root. Scripts never push to GitHub or upload Kaggle submissions.

- `preprocess.py`: the sole raw-to-processed entry point, configured by
  `configs/preprocessing.json`. Validates raw manifests, applies Python rules,
  verifies the three frozen JSON hashes and saves stats/text-free audits.
  First setup uses `--download-tokenizer`. Exact generation requires Python 3.12
  and `environment/requirements-preprocessing.txt`. Existing valid outputs are
  verified/reused; independent reproduction uses new `--output-dir`/`--report-stem`.
- `bm25.py --datasets train_gold --full`: evaluate full development data on all
  catalog items with `configs/bm25.json`. `--limit 32` is a smoke run. `--full`
  without dataset selection also creates the test CSV. Optional explicit derived
  input requires both `--processed-dir` and `--processed-manifest-sha256`.
- `tune_bm25.py --baseline <processed-run> --suite-id <new-ID> ...`: configurable
  staged tuning with hash-checked resume. No new tuning is part of finalization.
  `check_bm25_interaction.py` uses explicit plans; historical plans need new
  compatible processed-input references before reuse.
- `encode.py --config configs/encoder_e5_large_v2.json --gpu-config configs/encoder_gpu.json
  --full --run-id encoder_e5_large_processed`:
  create fresh processed embeddings and a verified `encoder_artifacts.json`.
  `--limit 32` is encoder-only smoke. Measured GPU execution preserves per-review
  vectors, chooses native BF16/FP32 and profiles safe batches by length. It stores
  FP32 arrays in source order and a compatibility mean, without choosing a final
  aggregation. Omit `--gpu-config` for the original fixed-batch Base/BGE path;
  that path also supports `--query-mode concat` as a separate comparison.
- `dense.py --full`: compare mean/max/top2/medoid with source-verified processed
  vectors. Re-encode first; the default config expects `encoder_e5_large_processed`.
- `submit_dense.py`, `check_dense_lengths.py`, `check_dense_topm.py`: configurable
  submission/diagnostic tools. Their dated default plans describe historical raw
  runs and require new compatible configs/artifacts for current data.
- `ltr.py prepare|cv|refit|predict`: shared candidate generation and frozen LTR.
  `mlp.py`/`run_mlp.sh` select MLP-only AWS conditions; `lambdamart.py` selects
  local CPU LambdaMART. Regenerate processed embeddings/caches first; old caches
  are rejected. `compare_ltr.py export|compare` checks identical cache/split identity.
- `check_environment.py`, `setup_environment.sh`: inspect interpreter, optional
  PyTorch/CUDA, Git revision and disk. Setup does not install packages.
- `package_for_aws.py`: produce a code-only ZIP under `dist/`; no data, vectors,
  credentials, logs or notebook outputs are included.
- `run_final.sh`: reserved final reproduction entry point, currently exits with
  an explicit not-implemented message.

Notebook subprocesses should use `sys.executable`; shell wrappers accept
`PYTHON_BIN` so execution uses the selected kernel. Historical development-stage
cleaning/diagnostic entry points are archived with their configs in
`runs/preprocessing_transition_20261104/legacy_code.zip`.

- `lora.py prepare|train|evaluate|export`: shared E5-large LoRA + optional
  conditional category auxiliary head. Training defaults to smoke; `--full`
  enables the full training fold, `--resume` restores an unchanged run at its
  last saved optimizer update. `evaluate` uses the selected checkpoint on the
  outer fold; `export` re-encodes catalog/train/test into a new vector folder.
  It does not train the cross-encoder or generate a Kaggle submission.
