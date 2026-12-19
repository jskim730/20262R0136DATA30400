# DATA304 Final Project — Review-to-Product Matching

Each query is a set of five reviews; the task is to return the ten most likely products from a 50,000-item catalog (Recall@10). This repository holds only what is needed to rebuild the submission CSV from the same inputs.

| CSV | Kaggle public Recall@10 | SHA-256 |
|---|---|---|
| **Final submission**: R2_FULL CSV + Top-10 boundary post-processing (stage 14) | **0.87239** | `ae0bc318b50d03bbb5c4c4155b4bed24d1f1ae5f04cc9e1392df21157d36a431` |
| R2_FULL Top-500 → fusion → column normalization (stage 13) | 0.85768 | `fa1385f4b17493316381c48b5cabafdd11e3bc2ac291c47f6966a5524a513209` |

## Requirements

- Python **3.12** (the pinned NumPy and SciPy have no wheels for older versions)
- PyTorch ≥ 2.6 (a CPU build is enough for `quick`; CUDA for `rescore` and `full`)
- bash for `scripts/run_all.sh` (on Windows, the Python commands below work without it)

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r environment/requirements.txt
```

## Inputs

Data, intermediate artifacts and the trained checkpoint are attached to the GitHub Releases [`reproduction-v1`](https://github.com/jskim730/20262R0136DATA30400/releases/tag/reproduction-v1) and [`reproduction-v2`](https://github.com/jskim730/20262R0136DATA30400/releases/tag/reproduction-v2). `scripts/00_release.py download <level>` fetches only the bundles a level needs, checks each against `configs/release_assets.json`, and extracts it into `data/` and `runs/`. Every stage re-verifies the four `data/raw/` files against `data/source_manifest.json` before it starts.

| Bundle | Release | Contents | Needed for |
|---|---|---|---|
| `data.tar.gz` | v1 | `data/raw/` source files and `data/processed/` | all levels |
| `replay_inputs.tar.gz` | v1 | Stage 1 archive, Top-200/500 test candidates, training receipts, fusion calibration, R2_FULL test scores | quick, rescore |
| `postprocess_inputs.tar.gz` | v2 | QQ plan and logits, same-leaf scores, category head (stage 14 inputs) | quick |
| `r2_full_checkpoint.tar.gz` | v1 | R2_FULL ModernBERT checkpoint | rescore |
| `test_sources.tar.gz` | v1 | full-test Contriever rankings, LambdaMART and BM25 assets | rescore |

Pretrained models are downloaded from the Hugging Face Hub at pinned revisions: `facebook/contriever-msmarco` (`abe8c149…`) and `tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss` (`4590c949…`).

## Reproduce

```bash
STUDENT_ID=<student id> bash scripts/run_all.sh            # quick (default)
```

Without bash:

```bash
python scripts/00_release.py download replay
python scripts/13_final_submission.py replay --run-id final_r2full
python scripts/14_boundary_postprocess.py --run-id final --student-id <student id>
```

Output: `runs/<run id>/submission.csv` (and `<student id>_final.csv`), 10 distinct product IDs for each of the 19,858 test queries. Stage 13 stops unless its CSV matches `fa1385f4…`; stage 14 writes `summary.json` with the SHA-256 of each step and stops unless all match, the last one being `ae0bc318…`.

| Mode | Command | Does | Hardware |
|---|---|---|---|
| quick | `bash scripts/run_all.sh` | archived R2_FULL test scores → stage 13 CSV; archived QQ and same-leaf scores → stage 14 final CSV; hashes must match | CPU, a few minutes |
| rescore | `SCORE_GPUS="0 1" bash scripts/run_all.sh rescore` | rescore all Top-500 candidates with the released checkpoint, then stage 13; the hash match is recorded in `summary.json` | GPU |
| full | `bash scripts/run_all.sh full` | retrain stages 01–13 from `data/raw/` in a fresh clone; `scripts/repin.py` writes new checkpoint hashes to `configs/` | several GPUs, days |

`rescore` and `full` end at the stage 13 CSV. Stage 14 reads QQ and same-leaf logits that were computed on the archived R2_FULL scores, and this repository does not retrain the QQ reranker, the adapted same-leaf R2 or the category head; their archived outputs are the stage 14 inputs. GPU training is not bit-identical across devices, so `full` produces a new CSV; `quick` is the exact reproduction.

## Pipeline

```text
data/raw ─ 01 preprocess ─┬─ 02 BM25 ───────────────────────────────┐
                          └─ 03/04 Contriever-msmarco + LoRA MaxSim ─┴─ 05/06 hybrid rankings → Stage 2 RRF candidates (Top-500)
                                                                                    │
          07 ModernBERT B0 → 08 overlap split → 09 D_new → 10 R2 / R2_FULL continuation
                                                                                    │
          11 fusion calibration → 12 Top-500 test scoring → 13 fusion + column normalization → R2_FULL CSV
                                                                                    │
          14 boundary post-processing (each step changes at most one Top-10 slot per query) → submission.csv
             1. same-leaf / QQ / root-category decision with a product-era term
             2. one CE-confirmed bare-product exchange with an updated column competition term
             3. one reference-for-reference exchange from review metadata (votes, rating, verified, length)
             4. one bare-for-bare exchange from seller-adjusted review-profile predictions
```

Stage 14 inputs: the QQ plan (R2_FULL Top-500 fused scores and the Top-30 positions rescored by a query-to-reference ModernBERT reranker), its logits, paired logits of the original and an adapted R2 for bare Top-30 candidates, and the Contriever category head used to predict the root category of products without training reviews. All of them are numeric arrays pinned by SHA-256 in `configs/boundary_postprocess.json`.

`scripts/run_all.sh full` lists every command in dependency order. Each `scripts/NN_*.py` is a thin entry point to the shared code in `src/review_matching/`; paths resolve from the repository root. `DATA_DIR`, `RAW_DATA_DIR` and `RUNS_DIR` override the default locations.

## Layout

```text
configs/              stage settings and pinned artifact hashes (keep byte-identical)
data/                 source_manifest.json; raw and processed data come from the Release
environment/          dependency pins
reports/              dnew_r2full_kaggle_20261204.json: expected input/output hashes read by stage 13
runs/                 run artifacts (not in Git)
scripts/              00_release.py … 14_boundary_postprocess.py, repin.py, run_all.sh, run_final.sh
src/review_matching/  common, data, retrieval, reranker, postprocess
tests/                unit tests on synthetic data: python -m unittest discover -s tests
```

## Rules followed

- No review text is sent to external LLMs or APIs; all models run locally.
- Test labels are never used. Column normalization and the competition terms use only the score matrix of the test queries (unsupervised use of test queries was approved by the instructor).
