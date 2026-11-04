# Execution entry points

- `check_environment.py`: inspect the exact Python interpreter/kernel, optional PyTorch/CUDA, Git revision and free disk. Standard library only when PyTorch is absent. Use `--require-cuda` when CUDA is required.
- `setup_environment.sh`: environment inspection only; it installs nothing. Notebook 02 checks the selected GPU kernel and installs `environment/requirements-encoder.txt` using that interpreter.
- `run_final.sh`: reserved final reproduction entry point; currently exits with status 2 and an explicit not-implemented message.

Run shell scripts with `bash scripts/<name>.sh` on SageMaker. If launched from a
notebook, set `PYTHON_BIN` to `sys.executable` so the shell uses the notebook's
kernel interpreter. Do not assume the terminal's `python` matches the kernel.
No script commits or pushes to GitHub.

- `encode.py --config configs/encoder_e5_base_v2.json --limit 32`: encoder-only
  smoke run, requiring data and a working GPU kernel. `--full` encodes all rows.
  `--query-mode concat` selects the comparison input. No retrieval/submission yet.
- `package_for_aws.py`: code-only upload ZIP under `dist/`, with no original data,
  models, credentials, execution logs, or notebook outputs.
- `bm25.py --limit 32`: CPU BM25 smoke retrieval against the complete catalog.
  `--full` evaluates all labeled queries and generates the full test CSV. Uses
  only NumPy and does not depend on encoder outputs or GPU setup.
- `bm25.py --datasets train_gold --query-ids <IDs.json>`: evaluate a fixed development
  subset in original order while searching the complete catalog. This cannot be
  combined with `--limit` or `--full`.
- `tune_bm25.py --suite-id <ID> --workers 1 --through P5 --finalize`: staged BM25
  comparisons with hash-checked resume, deterministic selection and final test CSVs.
  Search values come from `--search-config configs/bm25_tuning_search.json`.
  See `docs/BM25_개선_실행방법.md`. It never submits to Kaggle or modifies Git state.
- `check_bm25_interaction.py --plan configs/bm25_kb_interaction_20261103.json`:
  controlled k1/b comparison under fixed final preprocessing, with verified reuse,
  full-data confirmation and aggregate length/term-density diagnostics. Requires
  the referenced historical runs and retains all original baseline artifacts.
- `dense.py --limit 32` / `dense.py --full`: CPU float32 exact search using
  existing E5 per-review vectors. Compares mean/max/top2/medoid against all
  catalog items and reports development metrics plus the any-review oracle.
  Requires the pinned encoder/BM25/screening artifacts; see
  `docs/Dense_검색_실행방법.md`. No new encoding, fitting, ANN or test submission.
- `submit_dense.py --full`: generate `dense_top2_submission.csv` for all test
  queries using the selected frozen E5 exact scorer. Pins the development run,
  verifies encoder hashes/IDs and replays training candidates before label-free
  test retrieval. `--limit 32` produces a preview only. It never uploads the CSV.
- `check_dense_lengths.py`: offline tokenizer-only retention and rank diagnostics
  using pinned encoder/retrieval artifacts; includes per-review vs concat lengths
  and catalog field retention. Requires the local tokenizer files/manifest.
- `check_dense_topm.py`: bounded top-3/top-4 mean-score comparison using the same
  frozen E5 vectors, full catalog and fixed development queries; preserves top-2.
  Both follow `docs/Dense_후속_실험.md` and do not encode or fit a model.
  `submit_dense.py --config configs/dense_top3_submission.json --full` creates
  the separate Top-3 external-comparison candidate, with the same validation.
- `ltr.py prepare|cv|refit|predict`: shared frozen-encoder LTR pipeline,
  including hash-verified hybrid caches, LambdaMART/MLP comparison, inner
  Recall@10 early stopping, epoch-boundary MLP resume, refit and validated CSVs.
  `run_ltr.sh` forwards the same commands from any shell working directory.
  See `docs/LTR_실험과_AWS_실행.md` and notebook `05_ltr_experiments.ipynb`.
- `mlp.py` / `run_mlp.sh`: AWS entry point allowing only MLP cv/refit/predict;
  defaults to `configs/ltr_mlp_aws.json` and needs no LightGBM installation.
- `lambdamart.py`: local CPU entry point allowing only LambdaMART;
  defaults to `configs/ltr_lambdamart_local.json`.
- `compare_ltr.py export|compare`: portable OOF rank references for local/AWS
  comparison, verifying candidate IDs, catalog, gold, query order and splits.
