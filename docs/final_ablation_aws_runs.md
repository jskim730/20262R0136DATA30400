# Two final ablations: the C_new control and R2_FULL full-data training

> A development-time record. Commands and `src/`/`scripts/` paths refer to the pre-cleanup layout (commit `5d73d4f`); linked files that no longer exist are in that history. For current usage, follow the [reproduction guide](reproduction.md).

Two experiments are pre-registered for the report. The decision rules were set on 2026-12-02, before seeing results, and are not changed afterwards. Training runs on an AWS L4, scoring on TITAN, and submission CSVs are built on a local CPU. All Kaggle scores are team-reported.

| Experiment | Question | Training | Decision basis |
|---|---|---|---|
| C_new | what attached reviews and dates add to the CE, with initialisation, training amount and query-length distribution the same as D_new | 3 epochs from the public checkpoint, attachments and dates off | dev (3-review 45%, 5-review) + Kaggle |
| R2_FULL | the effect of growing training queries from 18,000 to 20,000 including dev | 1 epoch from D_new e3 in the R2 manner, 1,250 updates | Kaggle only (dev is in the training data, so in-sample) |

## 1. C_new: the proper control for document expansion

### Design (unchanged from the earlier design document)

This is the first actual training of C_new from the [document expansion CE design](document_expansion_ce_design.md). It uses the same public `tomaarsen` checkpoint as D_new, the same LR (1e-5), the same k distribution, the same 2,048 length and the same mining cache. The only difference is that attachments and date prefixes are off in every group. The config `configs/modernbert_document_expansion.json` (SHA-256 `161b06cc…`) and the input encoder code are the same as when D_new was trained, so the existing D_new scores can be used directly in the comparison.

### Pre-registered comparisons

- **Primary (dev):** on the Stage 2 RRF candidates, `select` (the formal control with C_new and D_new together) picks C_new's epoch on the fit half. On the assessment half at 45% overlap, report the R@10 difference `D_new_vs_C_new` with a paired bootstrap 95% interval. Also report the pure-CE comparison without fusion (`D_new_pure_vs_C_new_pure`) and the 20/35/55% sensitivity.
- **Secondary (dev):** `D_new_vs_C_new` and `D_new_pure_vs_C_new_pure` on the 2,000 five-review dev queries.
- **Kaggle:** build 4 CSVs by the same path as the D_new e3 Top-200 submission (`submit`, default fusion `ce_text_time`). Baselines: D_new raw 0.78759, raw+F 0.79685, column norm 0.81710, column norm+F 0.82425. If the assessment status is not `pass`/`inconclusive`, `submit` is blocked, and only raw is submitted with `submit-raw`.
- **Interpretation:** this experiment decides no adoption; it is an ablation that reports the contribution of document expansion. "The effect of attachments" is reported as the difference with attachments and dates both off; the effect of dates alone is not separated without T_new.

## 2. R2_FULL: training on all 20,000

### Design

| Item | Value | Reason |
|---|---|---|
| Initialisation | D_new epoch 3 (`605bfa4f…`) | same as R2 |
| Training groups | the 18,000 training-split queries (same groups as R2) + the 2,000 dev queries | |
| Updates | **1,250** (20,000 ÷ effective batch 16) | each query once, the same per-query exposure as R2; 1,125 would require dropping 2,000 arbitrarily |
| Training-split negatives | same as R2 (RRF cache + D_new re-mined top 10) | with the same seed, epoch and query, group contents equal R2's; only the attachment bank differs (below) |
| Dev negative buckets | the five-review Stage 1 RRF dev Top-200 (`modernbert_dev_rrf_top200_20261125`) minus each query's own gold | the same retrieval policy as training mining (epoch 5 dense + BM25, constant 20). The 1,876 queries with the gold included have 199 negatives, so the 101–200 bucket draws 1 of 99 |
| Dev hard negatives | from D_new e3 five-review scores (`docexp_s2rrf_d_five`, `c3fcc7cd…`), the score top 10 among the first 50 non-gold items in Stage 2 RRF order | training scored the first 50 of Stage 1 mining in-sample without attachments; dev uses out-of-sample scores on Stage 2 candidates with attachments on. 83.1% of dev hard negatives are within the Stage 1 Top-50 |
| Attachment bank | reviews of the 20,000 train + dev products | the same bank as test scoring; dev products drawn as negatives in training-query groups also get attachments |
| LR, warmup, precision | same as R2 (5e-6, 5%, BF16, 2,048) | warmup is a ratio, so 63 updates |

Because dev is part of the training data, R2_FULL's dev scores are in-sample and are not used for decisions.

### Pre-registered submission rules

- **F and the column norm T are fit on R2's dev scores (proxy).** R2 is the out-of-sample model trained with the same recipe on 18k. `scripts/full_data_export.py` accepts only R2's fit/assessment probe scores (checkpoint `f607d7e4…`) and applies them to the R2_FULL test logits. They are not refit after seeing public scores.
- Feeding R2's own test scores into this export reproduces the existing 4 R2 Top-200 CSVs hash-for-hash, and R3_RAW scores reproduce the 4 K5 Top-300 CSVs (checked locally on 2026-12-02). So only the test logits change.
- **First comparison (Top-200, column norm + `ce_text_time_rrf`):** against R2's 0.84399. The F source is the same; only the weights differ.
- **Final replacement (Top-300):** submit the Top-300 CSV only if the first comparison gains **at least +0.20 pp** (0.84599 or more). If Top-300 reaches **K5 0.84570 + 0.20 pp = 0.84770 or more**, the final submission switches to R2_FULL; otherwise K5 stays.
- There are no seed repeats, so 0.20 pp is not a statistical threshold but a practical one set from the differences between checkpoints so far (0.04–0.12 pp).

## 3. AWS run (SageMaker L4)

### Files to upload

- A new code ZIP, built locally with `.venv\Scripts\python.exe scripts/package_for_aws.py`.
- `dist/r2_full_dev_inputs_20261202.tar.gz` (4.7 MB, SHA-256 `0ff29b24ec51312de6f3093d8a5932ceba7f4bb58afd647b922b1eed4bb5a0db`). It contains only dev candidate IDs and D_new dev scores, no review text.
- Already expected in the existing AWS working folder: the D_new parent (`runs/docexp_d_new`), Step 1 train scores (`runs/dnew_step1_train_e3_20261128_gpu12`), the mining cache (`runs/modernbert_mine_titan`) and the input tar contents. A folder where R1–R3 were trained has all of them.

### Commands

Run from the existing project root (`20262R0136DATA30400`). The code ZIP is extracted over it from the parent folder.

```bash
set -e
set -o pipefail
cd /path/to/folder_with_code_zip_and_tar    # the parent folder of 20262R0136DATA30400
unzip -o review_matching_code_<actual_file_name>.zip
cd 20262R0136DATA30400
tar -xzf ../r2_full_dev_inputs_20261202.tar.gz
sha256sum runs/docexp_s2rrf_d_five/scores.npz   # c3fcc7cd2f7d83f91ad0a95d07133e7012e6813da488e234f4cf0deb73194f50

# R2_FULL: input checks → 2-update smoke → main training (about 2.5–3 hours)
bash scripts/dnew_continuation_aws.sh preflight R2_FULL
tmux new -s r2full
bash scripts/dnew_continuation_aws.sh all R2_FULL
```

Check that the preflight output shows `plan.groups` 20000, `sources.full_data.updates` 1250 and `dev_gold_in_candidates` 1876. The resulting run is `runs/dnew_e3_continuation_matched_R2_FULL`.

When R2_FULL finishes, train C_new on the same GPU. D_new took about 2.2 hours per epoch on the L4 (about 6.6 hours for 3 epochs); attachment tokens are only 65 of 728 per pair on average (9%), so C_new is estimated at about 6 hours.

```bash
tmux new -s cnew
python -u scripts/modernbert_document_expansion.py train \
  --arm C_new --epochs 3 --device cuda:0 --precision bfloat16 --auto-microbatch --offline \
  --run-id docexp_c_new 2>&1 | tee -a runs/docexp_c_new.log
```

If interrupted, add `--resume` to the same command (the R2_FULL script adds it automatically). Tars for transfer:

```bash
tar -czf ../r2_full_checkpoint.tar.gz \
  runs/dnew_e3_continuation_matched_R2_FULL/execution.json \
  runs/dnew_e3_continuation_matched_R2_FULL/summary.json \
  runs/dnew_e3_continuation_matched_R2_FULL/epoch_01.pt
tar -czf ../docexp_c_new_checkpoints.tar.gz \
  runs/docexp_c_new/execution.json runs/docexp_c_new/summary.json \
  runs/docexp_c_new/epoch_01.pt runs/docexp_c_new/epoch_02.pt runs/docexp_c_new/epoch_03.pt
sha256sum ../r2_full_checkpoint.tar.gz ../docexp_c_new_checkpoints.tar.gz
```

## 4. Scoring on TITAN

Extract the new code ZIP over the existing Stage 2 working folder and the checkpoint tars at the project root, and compare against the SHA-256 printed on AWS. Expose only free GPUs (by convention physical GPUs 1 and 2).

**C_new dev evaluation.** Reuses the D_new fit, assessment and five-review runs produced by the earlier `evaluate`.

```bash
export CUDA_VISIBLE_DEVICES=1,2
export OFFLINE=1
bash scripts/docexp_stage2_titan.sh evaluate-c
```

Results are in `rates["0.45"].comparisons.D_new_vs_C_new` and `five_review.comparisons` of `runs/docexp_s2rrf_assessment_cnew/summary.json`. The script stops if the formal selection picks a different D_new epoch than before.

**C_new test (Top-200, for Kaggle).** `C_EPOCH` is `selected_fused.C_new.epoch` in `runs/docexp_s2rrf_selection_cnew/summary.json`.

```bash
python -u scripts/modernbert_document_expansion.py score --kind test --train-run runs/docexp_c_new \
  --epoch "$C_EPOCH" --stage2-test-run runs/dnew_stage2_rrf_test_candidates \
  --score-gpus 0 1 --offline --run-id docexp_c_new_stage2_test
```

**R2_FULL test (Top-200 and the 201–300 tail).**

```bash
python -u scripts/modernbert_document_expansion.py score --kind test \
  --train-run runs/dnew_e3_continuation_matched_R2_FULL --epoch 1 \
  --stage2-test-run runs/dnew_stage2_rrf_test_candidates \
  --score-gpus 0 1 --offline --run-id dnew_e3_r2full_stage2_test
python -u scripts/stage2_test_expansion.py score --run-id dnew_e3_r2full_stage2_test_201_300 \
  --expansion runs/dnew_stage2_rrf_test_top300_20261129 \
  --base-candidates runs/dnew_stage2_rrf_test_candidates \
  --train-run runs/dnew_e3_continuation_matched_R2_FULL --epoch 1 --score-gpus 0 1
```

The tail only needs scoring after the first comparison passes.

## 5. Local CPU: submission CSVs

Bring the TITAN score runs (`execution.json`, `summary.json`, `scores.npz`) and the R2_FULL training receipts (`execution.json`, `summary.json`) into the local `runs/`.

**C_new**

```powershell
.venv\Scripts\python.exe scripts/modernbert_document_expansion.py submit --arm C_new --selection runs/docexp_s2rrf_selection_cnew --assessment runs/docexp_s2rrf_assessment_cnew --test-run runs/docexp_c_new_stage2_test --stage2-probe-run runs/docexp_s2rrf_probe_b0 --stage2-five-run runs/docexp_s2rrf_five_candidates_20261127 --stage2-test-run runs/dnew_stage2_rrf_test_candidates --run-id cnew_kaggle_top200
```

**R2_FULL Top-200 (first comparison)**

```powershell
.venv\Scripts\python.exe scripts/full_data_export.py --run-id r2full_kaggle_top200_rrf --train-run runs/dnew_e3_continuation_matched_R2_FULL --base-candidates runs/dnew_stage2_rrf_test_candidates --base-scores runs/dnew_e3_r2full_stage2_test --fit-scores runs/dnew_e3_r12_stage2_dev_20261129_R2_fit --assessment-scores runs/dnew_e3_r12_stage2_dev_20261129_R2_assessment --stage2-probe-run runs/docexp_s2rrf_probe_b0 --stage2-five-run runs/docexp_s2rrf_five_candidates_20261127
```

**R2_FULL Top-300 (if the first comparison passes)**: add `--expansion runs/dnew_stage2_rrf_test_top300_20261129 --tail-scores runs/dnew_e3_r2full_stage2_test_201_300` to the command above and change the run ID to `r2full_kaggle_top300_rrf`.

The submission file is `column_norm_fusion.csv`; the other three CSVs are kept as ablation records.

## 6. For the report

- The C_new result is "the effect of turning on attachments and dates together, with the same initialisation and training amount". Note that D_new's gain over the earlier epoch 2 (B0) mixes changes in candidates, epochs and length.
- For R2_FULL, note the limitations that there is no dev decision and that F was fit on R2 as a proxy. If R2_FULL's logit scale differs from R2's, F and T may not be optimal.
- Both experiments use a single seed.

## Implementation (pre-cleanup paths)

- R2_FULL groups: `full_data`, `dev_negatives` and `dev_hard_negatives` in `src/review_matching/dnew_continuation.py`; padding removal and the 20k attachment bank in `dnew_continuation_pairs.py`; config [dnew_continuation_full.json](../configs/dnew_continuation_full.json). The existing R1–R4 config hashes do not change.
- Proxy F export: `src/review_matching/full_data_export.py`.
- C_new TITAN evaluation: `evaluate-c` in `scripts/docexp_stage2_titan.sh`.
- Tests: `tests/test_dnew_continuation.py`.
