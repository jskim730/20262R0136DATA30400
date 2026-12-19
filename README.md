# DATA304 Final Project — Review-to-Product Matching

Each query is a set of five reviews; the task is to return the ten most likely products from a 50,000-item catalog (Recall@10). This repository holds the code that trains every stage and the commands that rebuild the submission CSV from the same inputs.

| CSV | Kaggle public Recall@10 | SHA-256 |
|---|---|---|
| **Final submission**: R2_FULL CSV + Top-30 rescoring (stage 14) | **0.87330** | `0e8e6243d4a7067775fb9557f168dca3579b0f9e5ec186188ca47e62c731f1ad` |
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

Data, intermediate artifacts and the trained checkpoint are attached to the GitHub Release [`reproduction-v1`](https://github.com/jskim730/20262R0136DATA30400/releases/tag/reproduction-v1). `scripts/00_release.py download <level>` fetches only the bundles a level needs, checks each against `configs/release_assets.json`, and extracts it into `data/` and `runs/`. Every stage re-verifies the four `data/raw/` files against `data/source_manifest.json` before it starts.

| Bundle | Contents | Needed for |
|---|---|---|
| `data.tar.gz` | `data/raw/` source files and `data/processed/` | all levels |
| `replay_inputs.tar.gz` | Stage 1 archive, Top-200/500 test candidates, training receipts, fusion calibration, R2_FULL test scores | quick, rescore |
| `postprocess_inputs.tar.gz` | QQ plan and logits, same-leaf scores, category head (stage 14 inputs) | quick |
| `r2_full_checkpoint.tar.gz` | R2_FULL ModernBERT checkpoint | rescore |
| `test_sources.tar.gz` | full-test Contriever rankings, LambdaMART and BM25 assets | rescore |
| `fit_inputs.tar.gz` | development-split QQ and same-leaf logits, packets and receipts for the stage 14 rescorer fit | fit |

Pretrained models are downloaded from the Hugging Face Hub at pinned revisions: `facebook/contriever-msmarco` (`abe8c149…`) and `tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss` (`4590c949…`). Preprocessing (stage 01) loads only the tokenizer vocabulary of `intfloat/e5-base-v2` to find unknown-token positions; no E5 model weights are used.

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

Output: `runs/<run id>/submission.csv` (and `<student id>_final.csv`), 10 distinct product IDs for each of the 19,858 test queries. Stage 13 stops unless its CSV matches `fa1385f4…`; stage 14 writes `summary.json` and stops unless its CSV matches `0e8e6243…`.

| Mode | Command | Does | Hardware |
|---|---|---|---|
| quick | `bash scripts/run_all.sh` | archived R2_FULL test scores → stage 13 CSV; archived QQ and same-leaf scores → stage 14 final CSV; hashes must match | CPU, a few minutes |
| rescore | `SCORE_GPUS="0 1" bash scripts/run_all.sh rescore` | rescore all Top-500 candidates with the released checkpoint, then stage 13; the hash match is recorded in `summary.json` | GPU |
| full | `bash scripts/run_all.sh full` | retrain stages 01–13 from `data/raw/` in a fresh clone; `scripts/repin.py` writes new checkpoint hashes to `configs/` | several GPUs, days |

`rescore` and `full` end at the stage 13 CSV. Stage 14 reads QQ and same-leaf logits that were computed on the archived R2_FULL scores; the archived outputs are the stage 14 inputs (`postprocess_inputs.tar.gz`). GPU training is not bit-identical across devices, so `full` produces a new CSV; `quick` is the exact reproduction.

### Training code for the stage 14 inputs

These models were trained on Colab, Kaggle (2× T4) and a GPU server; the code is the code that produced the archived inputs, but this repository has not rerun it end to end.

| Input | Entry points | Output |
|---|---|---|
| QQ reranker (ModernBERT, query-to-reference pairs) | `scripts/15_qq_reranker.py` (`torchrun --nproc-per-node 2`), then `scripts/qq_top30_pilot.py`, `scripts/qq_top30_full.py` (plan, scoring, export), `scripts/qq_top30_kaggle.py` (extra rotations) | `qq/plan.json`, `plan.npz`, `ids.npz`, `logits.npz` |
| Category head (Contriever, frozen) | `scripts/16_category_head.py --config configs/contriever_category_head.json` (pre-refactor code in `src/review_matching/legacy/`) | `category_head/heads.pt`, `product_features.npz` |
| Same-leaf adapted R2 | `scripts/17_same_leaf_prepare.py`, then `scripts/17_same_leaf_r2.py` (`torchrun --nproc-per-node 2`) | `same_leaf_scores.zip` |

Each script prints its options with `--help`.

## Pipeline

```text
data/raw ─ 01 preprocess ─┬─ 02 BM25 ───────────────────────────────┐
                          └─ 03/04 Contriever-msmarco + LoRA MaxSim ─┴─ 05/06 hybrid rankings → Stage 2 RRF candidates (Top-500)
                                                                                    │
          07 ModernBERT B0 → 08 overlap split → 09 D_new → 10 R2 / R2_FULL continuation
                                                                                    │
          11 fusion calibration → 12 Top-500 test scoring → 13 fusion + column normalization → R2_FULL CSV
                                                                                    │
          14 Top-30 rescoring → submission.csv
             one listwise linear model over the Top-30 of the post-QQ score; features: post-QQ score (offset),
             QQ bonus, same-leaf CE residual, product-era gap, review-metadata match (reference candidates),
             seller-adjusted review-profile match (bare candidates), root-category share, reference flag, log rank
```

Stage 14 inputs: the QQ plan (R2_FULL Top-500 fused scores and the Top-30 positions rescored by a query-to-reference ModernBERT reranker), its logits, paired logits of the original and an adapted R2 for bare Top-30 candidates, and the Contriever category head used to predict the root category of products without training reviews. All of them are numeric arrays pinned by SHA-256 in `configs/boundary_postprocess.json`. The rescorer's nine weights, feature means and scales were fitted once on the development split (listwise softmax, ridge 0.001, fit half only) and are pinned in the same config, together with the label-free 5:5 → 3:2 scale of the review-metadata evidence. The fitting code is `scripts/18_fit_rescorer.py` (`configs/unified_rescorer.json`, `src/review_matching/analysis/unified_rescorer.py`); its inputs are `fit_inputs.tar.gz`:

```bash
python scripts/00_release.py download fit
python scripts/18_fit_rescorer.py --dev-scores runs/rescorer_dev_scores --run-id rescorer_fit
```

This refits the weights on the development split and writes the same test CSV (`0e8e6243…`).

`scripts/run_all.sh full` lists every command in dependency order. Each `scripts/NN_*.py` is a thin entry point to the shared code in `src/review_matching/`; paths resolve from the repository root. `DATA_DIR`, `RAW_DATA_DIR` and `RUNS_DIR` override the default locations.

## Layout

```text
configs/              stage settings and pinned artifact hashes (keep byte-identical)
data/                 source_manifest.json; raw and processed data come from the Release
environment/          dependency pins
runs/                 run artifacts (not in Git)
scripts/              00_release.py … 17_same_leaf_r2.py, qq_top30_*.py, repin.py, run_all.sh, run_final.sh
src/review_matching/  common, data, retrieval, reranker, postprocess; analysis (helpers used by the same-leaf preparation),
                      legacy (pre-refactor modules used to train the category head)
tests/                unit tests on synthetic data: python -m unittest discover -s tests
```

## Rules followed

- No review text is sent to external LLMs or APIs; all models run locally.
- Test labels are never used. Column normalization and the stage 14 rescorer use only the test queries' scores and reviews, never labels (unsupervised use of test queries was approved by the instructor).
