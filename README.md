# DATA304 Final Project — Review-to-Product Matching

GitHub: <https://github.com/jskim730/20262R0136DATA30400>

Each query is a set of five reviews, and the task is to find the reviewed product in a 50,000-item catalog. The final submission scored a Kaggle Recall@10 of **0.85768**, as reported by the team. That submission uses column normalization strength 3, which was picked on the public leaderboard; the pre-registered strength 2 scored 0.85386.

## Pipeline

```text
raw JSON ─ preprocessing ─┬─ BM25 (k1=8, b=1) ──────────────┐
                          └─ Contriever-msmarco + LoRA MaxSim │
                               Stage 1 (epochs 5, 8), Stage 2 ┴─ weighted RRF candidates (Top-200 → Top-500)
                                                                         │
        ModernBERT reranker: B0 → D_new (dated sibling reviews attached) → R2 / R2_FULL continuation
                                                                         │
        sibling-review time/text evidence + RRF rank fusion (fit on R2 dev) → column normalization → Top-10
```

- Pretrained models: `facebook/contriever-msmarco` (revision `abe8c149…`) and `tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss` (revision `4590c949…`). Both are loaded at pinned revisions with verified file hashes.
- Design rationale and ablations: [pipeline rationale](docs/pipeline_rationale_dense_reranker.md).

## Repository layout

```text
src/review_matching/
  common/       JSON, hashing, run folders, shared training utilities, submission CSV checks
  data/         stage 0: source verification, preprocessing, processed-data loading, train/dev split
  retrieval/    stage 1: BM25, Contriever MaxSim Stage 1 and 2, hybrid rankings, Stage 2 RRF
  reranker/     stage 2: ModernBERT B0, D_new, R2/R2_FULL, candidate snapshots, Top-500 expansion
  postprocess/  stage 3: sibling-review evidence, fusion calibration, column normalization, final CSV
scripts/        00_release.py, 01_preprocess.py … 13_final_submission.py (one per stage), run_all.sh, run_final.sh
configs/        settings read by the pipeline, including pinned artifact hashes
tests/          unit tests on synthetic data
docs/           reproduction guide, design rationale, design notes cited by the report
reports/        experiments.csv, Kaggle and ablation records cited by the report, report source
environment/    dependency pins
review/         review of the assignment requirements and data
data/, reference/, runs/, cache/, dist/   source data, processed data and run artifacts (not in Git)
```

Every script calls the shared implementation in `src/review_matching/`. Paths resolve from the project root regardless of the working directory. The `DATA_DIR`, `RAW_DATA_DIR` and `RUNS_DIR` environment variables override the default locations.

## Data and environment

The source data, processed data, run artifacts and trained checkpoint are attached to the GitHub Release [`reproduction-v1`](https://github.com/jskim730/20262R0136DATA30400/releases/tag/reproduction-v1). `scripts/00_release.py` downloads the bundles a level needs, checks them against the SHA-256 values in `configs/release_assets.json`, and extracts them into `data/` and `runs/`. Before starting, every stage re-verifies the four `data/raw/` files against `data/source_manifest.json`. The course reference files listed in the same manifest are not pipeline inputs, so they are not redistributed; they are checked only if present in `reference/`.

| Bundle | Contents | Size | Needed for |
|---|---|---|---|
| `data.tar.gz` | the four `data/raw/` files and the processed data in `data/processed/` | 193 MB | all levels |
| `replay_inputs.tar.gz` | Stage 1 archive, Top-200/500 test candidates, R2_FULL training receipts, fusion calibration, R2_FULL test scores | 223 MB | replay, rescore |
| `r2_full_checkpoint.tar.gz` | R2_FULL ModernBERT checkpoint | 556 MB | rescore |
| `test_sources.tar.gz` | full-test Contriever rankings, LambdaMART and BM25 assets | 297 MB | rescore |

The pretrained models (Contriever, ModernBERT) are not redistributed. They are downloaded from the Hugging Face Hub at pinned revisions.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu   # use a CUDA build for GPU stages
python -m pip install -r environment/requirements.txt
```

Preprocessing runs in this order: HTML/entity/whitespace cleanup, then removal of exact Features/Description duplicates and clear decoration in the catalog, then spelling normalisation at tokenizer UNK positions. IDs, labels, row and review order, and metadata are preserved, and no text is truncated. The three JSON files in `data/processed/` (UNK positions found with the e5-base-v2 tokenizer) and `data/processed/contriever/` (Contriever tokenizer) are byte-identical. Only tokenizer files are used, never model weights. See the [preprocessing record](reports/preprocessing.md).

## Reproduction

The [reproduction guide](docs/reproduction.md) covers input layout, checkpoint rescoring and the full training order.

```bash
python scripts/00_release.py download replay              # data and replay inputs (about 420 MB)
bash scripts/run_final.sh replay --run-id final_replay    # archived scores → CSV, checks SHA-256 fa1385f4…a513209
```

On Windows without bash, run `python scripts/13_final_submission.py replay --run-id final_replay`.

| Level | Download | Run | Hardware |
|---|---|---|---|
| replay | `download replay` | `run_final.sh replay` | CPU, a few minutes |
| rescore | `download rescore` | `run_final.sh rescore --run-id final_rescore --score-gpus 0 1` | GPU |
| full training | `download train` | `bash scripts/run_all.sh` | several GPUs, days |

Unit tests need no data: `python -m unittest discover -s tests`.

## Verification status

After the refactor, outputs were compared with the archived artifacts on Windows with Python 3.12 and PyTorch 2.6.0 (CPU).

| Stage | Check | Result |
|---|---|---|
| final CSV replay | rebuild the CSV from archived scores | SHA-256 `fa1385f4…` matches |
| clean-copy replay | Git files only: `download replay` → `run_final.sh replay` | SHA-256 `fa1385f4…` matches |
| Release bundles | `download rescore` (4 bundles plus pinned ModernBERT), preprocessing step after `download train` | checksums verified, extraction OK, processed data verified |
| preprocessing | both configs rebuilt from the raw data with the refactored code (the Release's `data/processed/`) | three JSON files, audits and manifest byte-identical |
| LambdaMART fit | assets rebuilt | model and Stage 2 weights byte-identical, manifest content identical |
| fusion calibration | refit on R2 dev scores, then replay | weights and temperature within 1e-14, CSV hash matches |
| overlap split | `fusion.npz` rebuilt | byte-identical |
| dev candidate snapshots | Stage 1 RRF dev Top-200, five-review dev (Stage 2 RRF) | byte-identical |
| test candidates | Stage 2 RRF Top-200 / Top-500 | arrays identical / byte-identical |
| BM25 | full train Top-100 rankings | byte-identical |
| hybrid dev rankings | candidates and BM25 ranks | byte-identical |
| unit tests | `tests/` | pass |

The GPU stages (Contriever training, test ranking generation, ModernBERT training and scoring) were not re-run after the cleanup. Their code changes are limited to removing branches unused by the final path and moving modules; random-number consumption order and file formats are unchanged.

## Assignment rules

- Review text, summaries and rewritten reviews are never sent to external LLMs or APIs. All models run locally.
- Test-query labels are never used. Column normalization is a transductive post-processing step over the score matrix of all test queries; unsupervised use of test queries was approved by the instructor (2026-11-27).
- e5-large-v2, ruled out during development, is not used anywhere on the final path.
- The assignment requirements are reviewed in [requirements and data review](review/requirements_and_data_review.md).

## Rebuilding the Release bundles (maintainers)

```bash
python scripts/00_release.py build          # writes bundles to dist/release/ and their SHA-256 to configs/release_assets.json
```

Bundles are packed from a sorted file list with fixed timestamps, so the same inputs give the same hash. Create a GitHub Release tagged `reproduction-v1` and attach the four files in `dist/release/`.

## Records

- [Experiment log](reports/experiments.csv): config, seed, data hash and score for every submission and development run.
- [Kaggle results](reports/dnew_r2full_kaggle_20261204.json): the final submission and its comparison runs.
- Exploratory code, notebooks and interim documents from development remain in the repository history (before commit `5d73d4f`).
