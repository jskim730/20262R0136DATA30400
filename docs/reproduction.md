# Reproducing the final submission (R2_FULL Top-500)

The final submission takes R2_FULL epoch 1 scores on the Stage 2 RRF Top-500, fuses them with sibling-review time/text evidence and RRF ranks, and applies column normalization (strength 3, `T_F=1.3741944196909293`). Its Kaggle Recall@10, as reported by the team, is **0.85768**. Strength 3 was picked on the public leaderboard; the pre-registered strength 2 scored 0.85386. The submission and comparison runs are recorded in the [Kaggle results](../reports/dnew_r2full_kaggle_20261204.json).

There are three reproduction levels.

| Level | Hardware | Inputs | Result |
|---|---|---|---|
| 1. replay | CPU, a few minutes | archived scores, candidates and training receipts | checks the CSV's SHA-256 against the reference |
| 2. rescore | GPU | R2_FULL checkpoint | rescoring with the same code; whether the hash matches is recorded in `summary.json` |
| 3. full training | GPU | source data only | reruns every stage in the order of `scripts/run_all.sh` |

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu   # use a CUDA build for GPU stages
python -m pip install -r environment/requirements.txt
```

To rebuild `data/processed/` byte for byte, use Python 3.12 (Unicode 15.0.0) and `environment/requirements-preprocessing.txt`.

## 1. Rebuild the CSV from archived scores (replay)

The required files come as bundles in the GitHub Release `reproduction-v1`. Each bundle is checked against its SHA-256 in `configs/release_assets.json` and extracted at the repository root.

```bash
python scripts/00_release.py download replay
```

After extraction the layout is:

| Path | Required files |
|---|---|
| `data/raw/` | the four data files in the source manifest (the three `reference/` files are checked only if present) |
| `data/processed/` | `catalog.json`, `train_gold.json`, `test_queries.json`, `manifest.json` |
| `runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz` | Stage 1 archive (SHA-256 in `configs/contriever_submission.json`) |
| `runs/dnew_stage2_rrf_test_candidates/` | `test_candidates.npz`, `summary.json` |
| `runs/dnew_stage2_rrf_test_top500_20261203/` | `test_candidates.npz`, `summary.json`, `expansion.json`, `tail/test_candidates.npz`, `tail/summary.json` |
| `runs/dnew_e3_continuation_matched_R2_FULL/` | training `execution.json`, `summary.json` |
| `runs/r2full_k10_fusion_calibration_20261203/` | `r2full_dev.json`, fit on R2 dev |
| `runs/dnew_e3_r2full_stage2_test/`, `runs/dnew_e3_r2full_stage2_test_201_500/` | `scores.npz`, `execution.json`, `summary.json` for each rank range |

```bash
bash scripts/run_final.sh replay --run-id final_replay
```

On Windows without bash: `python scripts/13_final_submission.py replay --run-id final_replay`.

The outputs are `runs/final_replay/submission.csv` and `summary.json`. The script checks the candidate and score files, query and product order, training receipts and calibration hash, and writes **10 distinct product IDs for each of the 19,858 queries**. It succeeds when the CSV's SHA-256 is:

```text
fa1385f4b17493316381c48b5cabafdd11e3bc2ac291c47f6966a5524a513209
```

To use a recomputed calibration, create a new run with `scripts/11_calibration.py` and add `--calibration-run runs/<new run>`. Recomputed weights differ from the archived ones only at about 1e-14 because of floating-point summation order, and are checked to be within a relative tolerance of 1e-9. The local check produced the same CSV hash.

## 2. Rescore from the checkpoint (rescore)

The `rescore` level adds the R2_FULL checkpoint (`runs/dnew_e3_continuation_matched_R2_FULL/epoch_01.pt`) and the test rankings and LambdaMART assets for rebuilding the Top-500 to the replay inputs. It also downloads the original ModernBERT model and tokenizer at the pinned revision (`4590c949…`) into `cache/huggingface/hub`.

```bash
python scripts/00_release.py download rescore
bash scripts/run_final.sh rescore --run-id final_rescore --score-gpus 0 1
```

GPU numbers are the CUDA indices visible to the process. Rerunning the same command resumes unfinished scoring. Ranks 1–200 and 201–500 are scored in FP32, then the same fusion and column normalization are applied. Because the scores are new, the CSV hash may differ across hardware; whether it matches is recorded as `matches_reference` in `summary.json`.

To also rebuild the Top-500 candidates, add `--test-source-run runs/contriever_hybrid_kaggle_test_source_20261203`. The dense ranking files, LambdaMART and Stage 2 weights, and BM25 cache it needs are in the `rescore` bundles.

## 3. Full training

[`scripts/run_all.sh`](../scripts/run_all.sh) runs every stage from the source data to the submission CSV in dependency order. Run IDs match the names pinned in `configs/`. Stage scripts and modules:

| Stage | Script | Module | Device | Output |
|---|---|---|---|---|
| 0 preprocessing | `01_preprocess.py` | `data.pipeline` | CPU | `data/processed/`, `data/processed/contriever/` |
| 1a BM25 | `02_bm25.py` | `retrieval.bm25_run` | CPU | `bm25_v3_fixed_20261104_full` |
| 1b Contriever Stage 1 | `03_stage1_contriever.py` | `retrieval.stage1_training` | GPU | `contriever_maxsim_chunk8_eval16` (epochs 5 and 8 used) |
| 1c Contriever Stage 2 | `04_stage2_contriever.py` | `retrieval.stage2_training` | GPU | `contriever_stage2_round1` (`weights_epoch_04_q18000.pt` used) |
| 1d hybrid dev rankings | `05_hybrid_validation.py evaluate` | `retrieval.hybrid` | CPU | `contriever_hybrid_validation_20261117` |
| 1e test rankings | `06_hybrid_test.py fit`, `generate` | `retrieval.hybrid_kaggle` | CPU / GPU | assets folder, `contriever_hybrid_kaggle_test_source_20261203` |
| 2a candidate snapshots | `09_dnew.py prepare-*` | `reranker.expansion`, `retrieval.stage2_rrf` | CPU | dev Top-200 (Stage 1 RRF), five-review dev, test Top-200 (Stage 2 RRF) |
| 2b ModernBERT B0 | `07_modernbert_b0.py` | `reranker.modernbert` | GPU | mining, epoch-2 training, overlap probe scores |
| 2c overlap split | `08_overlap_split.py` | `reranker.overlap_split` | CPU | `modernbert_overlap_fusion_epoch2_k200` |
| 2d D_new | `09_dnew.py train`, `score` | `reranker.expansion*` | GPU | `docexp_d_new`, train and five-review scores |
| 2e R2 / R2_FULL | `10_continuation.py` | `reranker.continuation*` | GPU | `dnew_e3_continuation_matched_R2`, `_R2_FULL` |
| 3a calibration | `11_calibration.py` | `postprocess.calibration` | CPU | `r2full_k10_fusion_calibration_20261203` |
| 3b test Top-500 | `09_dnew.py score --kind test`, `12_test_top500.py` | `reranker.test_expansion` | CPU / GPU | scores for ranks 1–200 and 201–500 |
| 3c submission | `13_final_submission.py` | `postprocess.final_submission` | CPU | `submission.csv` |

GPU training is not bit-identical across devices and library versions. To continue from newly trained artifacts, replace the pinned hashes in the settings below with the new artifacts' values. The hash checks exist to stop artifacts from different runs being mixed.

| Config | Key | Pins |
|---|---|---|
| `configs/contriever_submission.json` | `stage1_archive_sha256` | Stage 1 archive |
| `configs/contriever_hybrid.json` | `evaluation.stage2_archive_sha256` | Stage 2 archive |
| `configs/contriever_maxsim_stage2.json` | `init_member_sha256` | Stage 1 checkpoint used to initialise Stage 2 |
| `configs/contriever_stage2_rrf.json` | `stage2_sha256` | checkpoint used by Stage 2 RRF |
| `configs/dnew_continuation*.json` | `parent_sha256`, `test_score_sha256`, `full_data.*_sha256` | D_new checkpoint and scores |
| `configs/final_submission.json`, `reports/dnew_r2full_kaggle_20261204.json` | `calibration_sha256`, checkpoint/score/CSV hashes | final submission record |

Full training has not been re-run since this cleanup. What was verified locally after the refactor (Windows, Python 3.12, PyTorch 2.6.0 CPU) is listed in the [README](../README.md#verification-status).
