# Canonical processed data

`catalog.json` (50,000), `train_gold.json` (20,000), and `test_queries.json`
(19,858) are the approved inputs for retrieval, encoding and training.
Their bytes equal the formerly approved development dataset; stable filenames
now replace version-specific dataset directories. Generated files are Git-ignored.

Run `python scripts/01_preprocess.py` from the project (or any working directory
with an absolute entry-point path). Rules live in `configs/preprocessing.json`.
First setup: install `environment/requirements-preprocessing.txt` under Python
3.12 / Unicode 15.0.0 and add `--download-tokenizer` to prepare hash-pinned files.
No intermediate data or model embeddings are required; no external LLM is used.

The pipeline validates supplied originals, schema, IDs, labels, metadata and
review order. It saves full texts without 512-token truncation. It composes
HTML/entity/whitespace rules, exact Features/Description deduplication and narrow
ornament removal, then UNK-offset-aware notation/word-boundary normalization.
Ambiguous icons and unsupported words are retained. Broad ad/history deletion is
not part of this policy.

`manifest.json`, `config.json`, `summary.json`, `code/`, and text-free per-dataset
audits record provenance, stage totals, runtime versions and expected byte hashes.
`reports/preprocessing.md` contains the aggregate report. Correct existing data
is verified and reused. Use `--output-dir data/reproduction --report-stem
reports/preprocessing_reproduction` for an independent regeneration.

The shared `load_source` defaults here, with no raw fallback. `DATA_DIR` must
point to canonical processed data; `RAW_DATA_DIR` is for originals. Explicit
derived BM25 overrides require a pinned manifest hash and metadata validation.
Raw E5 vectors and raw LTR caches cannot be mixed with these inputs. Keep historical
runs as records and rebuild embeddings/candidates before new dense/LTR experiments.

Obsolete intermediate JSON directories were removed after equality verification.
Their configs, code and manifests remain in `runs/preprocessing_transition_20261104/`.
See `reports/preprocessing_finalization_20261105.md` for the transition checks.
