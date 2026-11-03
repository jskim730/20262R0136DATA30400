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
