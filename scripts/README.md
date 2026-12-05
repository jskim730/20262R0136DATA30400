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
- `contriever_maxsim_server.py --check-data`: verify the Contriever data,
  split and BM25 mining inputs before training.
- `zeroshot_biencoder.py --check-data`: verify inputs and split for frozen
  evaluation. Use `--config configs/zeroshot_biencoder_e5_v1.json` for E5 v1.
- `encode.py --config <encoder-config> --limit 32`: smoke-test a configured
  encoder. Full runs save a verified `encoder_artifacts.json`. With a GPU
  config, measured batching preserves per-review FP32 vectors.
- `dense.py --config <dense-config> --full`: compare mean/max/top2/medoid with
  source-verified processed vectors. The default config records the historical E5 v2
  experiment and its embeddings have been retired.
- `submit_dense.py`, `check_dense_lengths.py`, `check_dense_topm.py`: configurable
  submission/diagnostic tools. Their dated default plans describe historical raw
  runs and require new compatible configs/artifacts for current data.
- `ltr.py prepare|cv|refit|predict`: shared candidate generation and frozen LTR.
  `mlp.py`/`run_mlp.sh` select MLP-only AWS conditions; `lambdamart.py` selects
  local CPU LambdaMART. For `prepare`, pass a config with compatible processed
  embeddings to build a new cache. The default records the historical E5 v2 inputs.
  `compare_ltr.py export|compare` checks identical cache/split identity.
- `review_memory.py --base-csv <test-submission.csv> --run-id <new-ID>`: add the gold
  product of each test query's most similar labeled query (review TF-IDF) at rank 10
  when absent. CPU, NumPy/SciPy only (`environment/requirements-review-memory.txt`).
  `--dev-run` measures the cost on a BM25-layout ranking. See `docs/Review_memory_리뷰기억.md`.
- `check_environment.py`, `setup_environment.sh`: inspect interpreter, optional
  PyTorch/CUDA, Git revision and disk. Setup does not install packages.
- `package_for_aws.py`: produce a code-only ZIP under `dist/`; no data, vectors,
  credentials, logs or notebook outputs are included.
- `dense_ablation_titan.sh`: source for the TITAN ablation launcher. The existing
  deployment installs a copy at `logs/dense_ablation_titan.sh`; the collector
  checks that copy against the source in `scripts/` using the remote receipt.
- `fusion_calibration_exploration.py`: rerun the R2_FULL ranking export from
  saved scores and calibration. See [R2_FULL replay](../docs/R2_FULL_재현.md).
- `run_final.sh replay|rescore --run-id <new-ID>`: reproduce the selected
  R2_FULL Top-500 CSV or rescore its candidates with the trained checkpoint.
  Both call `final_submission.py`. See [required assets and commands](../docs/R2_FULL_재현.md).

Notebook subprocesses should use `sys.executable`; shell wrappers accept
`PYTHON_BIN` so execution uses the selected kernel. Historical development-stage
cleaning/diagnostic entry points are archived with their configs in
`runs/preprocessing_transition_20261104/legacy_code.zip`.
