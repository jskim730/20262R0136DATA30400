# Experiments after R3_RAW: the remaining headroom

> A development-time record. Commands and `src/`/`scripts/` paths refer to the pre-cleanup layout (commit `5d73d4f`); linked files that no longer exist are in that history. For current usage, follow the [reproduction guide](reproduction.md).

Written 2026-12-01 · design before implementation · for Codex review

R3_RAW Top-300 column norm + F is the best record at Kaggle 0.83563 (team-reported). R2 and R3 test scoring is in progress. This document recomputes the remaining headroom from local artifacts and sets priorities and pre-registered comparisons for the next experiments. The earlier designs are the [D_new follow-up design](dnew_followup_design.md) and the continuation run guide (`docs/D_new_AWS_continuation_run.md`, removed). Unless marked otherwise, the numbers below were computed locally for this document. All Kaggle scores are team-reported.

## 0. Working rules

- Follow `AGENTS.md`: no push; do not print review text, keep only aggregates; server uploads and runs and AWS training happen after user approval.
- Continuous values (temperature, strength, weights) are not chosen on public scores. Kaggle is used as one submission per pre-registered question.
- Kaggle results are recorded in `reports/` and `reports/experiments.csv` only after the user reports them.

## 1. Where things stand

| System | Candidates | raw | raw + F | column norm + F |
|---|---|---:|---:|---:|
| D_new e3 | Stage 2 RRF Top-200 | 0.78759 | 0.79685 | 0.82425 |
| R3_RAW e1 | Top-200 | 0.80219 | not submitted | 0.83502 |
| **R3_RAW e1** | **Top-300** | 0.80138 | not submitted | **0.83563** |

- R3_RAW beats D_new by +1.46 pp raw and +1.08 pp with column norm + F.
- Extending to Top-300 gave −0.08 pp raw and +0.06 pp with column norm + F, so there is essentially nothing to gain from candidate depth.
- R2 and R3 test scores are not yet available. Once R2's Kaggle score arrives, R3_RAW − R2 is the net effect of test-query SSL.

## 2. Facts established this time

### 2.1 Dev results of the continuation arms (45% overlap simulation, 1,000 assessment queries)

Values from `runs/dnew_continuation_dev_comparison_20261129/summary.json`.

| Model | T | CE R@10 | CE + F R@10 | F with / without overlap |
|---|---:|---:|---:|---|
| D_new e3 | 0.888 | 0.655 | 0.655 | 0.764 / 0.565 |
| R1 | 0.881 | 0.654 | 0.652 | 0.753 / 0.569 |
| R2 | 0.776 | 0.662 | 0.675 | 0.764 / 0.602 |
| R3_RAW | 0.761 | 0.668 | 0.675 | 0.778 / 0.591 |
| R3 | 0.756 | 0.666 | 0.673 | 0.773 / 0.591 |

- R1 is zero as a control; the gain comes from re-mined negatives (R2). R2 vs R1 with CE + F is +2.3 pp, interval [+1.0, +3.7].
- R2, R3_RAW and R3 are indistinguishable on dev. The effect of test-query SSL is not visible on dev, so it is judged on Kaggle.

### 2.2 Checkpoint ensembles give no gain

All subsets of five checkpoints (D_new, R1, R2, R3_RAW, R3) were combined by averaging `logit/T` and refit with the same F. The best combinations, R2+R3 and R2+R3_RAW+R3, reach CE + F 0.677: +12/−10 and +9/−7 against R3_RAW alone at 0.675. Mixing in D_new makes it worse (0.663–0.671). Arms continued 1 epoch each from the same parent are too similar. **Ensembles are dropped from the plan**, to be revisited if an independently trained model, not a continuation arm, becomes available.

### 2.3 R3_RAW hardly absorbed column norm (label-free test metrics)

| Metric | D_new e3 | R3_RAW |
|---|---:|---:|
| raw rank-1 excess duplicates | 5,110 | 5,029 |
| rank-1 excess duplicates after column norm | 2,706 | 2,694 |
| top-10 products changed by column norm (per query) | 2.057 | 1.922 |
| rank-1s changed by column norm | 4,703 | 4,294 |

- Expected, since the raw teacher was distilled. Whether column norm is absorbed is judged from R3 (the column norm teacher).
- The two models' raw top 10s overlap by 8.70/10 on average.

### 2.4 RRF rank is missing from F, and adding it raises dev substantially

The current F (`ce_text_time`) uses CE rank, logit gap to rank 1, reference presence, review TF-IDF tail and time tail. It does not use the rank in the Stage 2 RRF that produced the candidates. The candidate matrix `rows` is stored in descending RRF score order (`stage2_candidates` in `src/review_matching/contriever_stage2_rrf.py:33`, pre-cleanup), so the column index is the RRF rank. One feature, `−log(1 + RRF position)`, was added and F refit the same way.

**45% overlap simulation (fit on the fit half, 1,000 assessment queries)**

| Model | F | F + RRF | Newly right / lost | 95% interval | With / without overlap |
|---|---:|---:|---:|---|---|
| D_new e3 | 0.655 | 0.689 | 51 / 17 | [+1.9, +5.0] | 0.776 / 0.618 |
| R2 | 0.675 | 0.706 | 46 / 15 | [+1.6, +4.6] | 0.796 / 0.633 |
| R3_RAW | 0.675 | 0.707 | 47 / 15 | [+1.7, +4.7] | 0.800 / 0.631 |
| R3 | 0.673 | 0.705 | 44 / 12 | [+1.8, +4.6] | 0.800 / 0.627 |

R3_RAW's standardised coefficients are CE rank 0.584, logit gap 1.683, reference presence −1.056, text 0.449, time 0.231 and **RRF 0.511**. The RRF coefficient is positive and does not replace other features.

**2,000 five-review dev queries (D_new e3, no attachments, cross-fit on two halves)**

| Configuration | R@10 | R@1 |
|---|---:|---:|
| RRF alone | 0.6015 | — |
| CE alone | 0.6275 | 0.3025 |
| CE + logit gap | 0.6275 | 0.3025 |
| CE + logit gap + RRF | **0.6900** | 0.3555 |

The difference is +6.25 pp (+179/−54), interval [+4.8, +7.7]. Candidate R@200 is 0.9525.

**Leakage check**
- Probe candidates were retrieved with the 3-review probe queries (`docexp_s2rrf_probe_b0`, probe RRF R@10 0.5105), so the CE and RRF see the same 3-review information.
- Stage 1 epoch 5 and the Stage 2 Contriever were trained on the 18,000 training queries; the 2,000 dev queries were not used for training. Codex re-checks the Stage 2 Contriever's training split from its receipts.
- Five-review dev RRF alone at 0.6015 is at a similar level to the earlier RRF Kaggle score of 0.58193, so dev is not abnormally high.

**Interpretation.** The CE and RRF make different errors; an earlier note found that epoch-2 CE and LambdaMART top 10s overlapped by only 3.8/10. The project had planned an RRF combination after the CE but never ran it. On test, attachments make the CE stronger on overlap queries than on dev, so the gain is expected to be smaller than on dev. Even on overlap queries the dev gain was +2.2 pp (0.778 → 0.800). **The expected test gain is +1.5–3 pp.**

## 3. Priorities

| Order | Experiment | Resources | Expected gain | Basis |
|---|---|---|---|---|
| **P0** | add RRF rank to F (`ce_text_time_rrf`) | local CPU, a few hours | **+1.5–3 pp** | §2.4 |
| P0b | three component ranks (epoch 5 dense, BM25, Stage 2) instead of RRF | local CPU | +0–1 pp over P0 | only if P0 is positive |
| P1 | apply the same pipeline when R2/R3 test scores arrive | local CPU | 0 to +1 pp | §§2.1, 2.3 |
| P2 | SSL round 2: full-pipeline teacher, all test queries | AWS L4 + TITAN | undetermined | decided by R2/R3 Kaggle |
| P3 | hard pseudo-labels from 5-vs-5 sibling pairs | AWS | undetermined | decided after P2 |
| P4 | training from scratch on all 20k + SSL | AWS about 9 hours + TITAN 8 hours | +0–1 pp | once at the end; no dev evaluation afterwards |

**Dropped from the plan**
- Candidate depth extension: Top-300 gave +0.06 pp.
- Checkpoint ensembles: §2.2.
- Training-query bank correction, Sinkhorn, GNN: the grounds in §§2.4 and 3 of the earlier document still hold.
- Retuning column norm strength or T: that would be tuning on public scores.

## 4. P0: adding RRF rank to F

### 4.1 Code changes

1. Add the method `ce_text_time_rrf` to `fusion_inputs` (`document_expansion_evaluation.py:107`, pre-cleanup). The `order` used for sorting is the original column index, so append the feature `−log1p(order)` at the end. Existing `ce_text_time` and `ce_time` outputs must be byte-identical.
2. Add a precondition check that `rows` is in RRF order:
   - dev probe: the row order of `probe_candidates.npz` in `docexp_s2rrf_probe_b0`
   - test: the output of `stage2_candidates`; for Top-300, the first 200 columns must equal the Top-200 matrix (re-checking an already verified fact)
   - method: if stored RRF scores exist, check they are descending; otherwise check via the SHA-256 chain of the candidate generation receipts.
3. Make the method selectable in the config (`fusion_method`), defaulting to the existing `ce_text_time`.
4. Check that `submissions()` uses the same method for dev fitting and test application, and record the method name and coefficients in the receipt.
5. Tests: inputs with shuffled column order are rejected, and output SHA-256 of existing methods is unchanged.

### 4.1a Implementation status (2026-12-01)

- Added `FUSION_METHODS`, `fusion_method(cfg, method)` and `fusion_inputs(..., "ce_text_time_rrf")` to `document_expansion_evaluation.py` (pre-cleanup). The RRF method is rejected without `cfg["stage2_rrf"]`.
- `submissions(..., method=None)`: defaults to the existing `ce_text_time` and records `fusion_method` in the summary. Dev text and time tail quantiles are computed without the RRF column.
- CLI: `scripts/stage2_test_expansion.py export --fusion-method ce_text_time_rrf` and `scripts/modernbert_document_expansion.py submit --fusion-method ...` (Stage 2 candidates required).
- Two tests added (RRF column values, unchanged existing features, method checks); all 219 pass.
- Order check: recomputing `stage2_candidates` for the dev probe candidates (`docexp_s2rrf_probe_b0`) from the three stored component ranks gives an identical matrix. The first 200 columns of test Top-300 equal the Top-200 matrix.
- Regression check: rerunning the same CLI with `ce_text_time` into `runs/dnew_r3raw_top300_control_20261201` gives 4 CSVs whose SHA-256 all match the existing records (including the 0.83563 file).

**Dev results (actual code path, fit once at 45%, 1,000 assessment queries)**

| Overlap | D_new F → F_rrf | R3_RAW F → F_rrf | R3_RAW right/lost, 95% interval |
|---:|---|---|---|
| 20% | 0.609 → 0.651 | 0.634 → 0.664 | +46/−16, [+1.5, +4.5] |
| 35% | 0.637 → 0.670 | 0.659 → 0.684 | +41/−16, [+1.1, +4.0] |
| 45% | 0.655 → 0.689 | 0.675 → 0.707 | +47/−15, [+1.7, +4.7] |
| 55% | 0.675 → 0.701 | 0.695 → 0.724 | +43/−14, [+1.5, +4.4] |

The lower bound exceeds 0 at every rate. The slight decrease in gain as overlap grows fits the expectation that the test gain will be smaller than on dev.

**Test outputs**: `runs/dnew_r3raw_top300_rrf_20261201` (T=0.7609190582276761; standardised coefficients CE rank 0.596, logit gap 1.687, reference −0.966, text 0.413, time 0.201, RRF 0.510)

| File | SHA-256 | Use |
|---|---|---|
| `column_norm_fusion.csv` | `0f779bb9fb52e8b78f0bacc6d42f0eb72f58a13a4c198a95b9fd77d435fd94f9` | **K5** |
| `raw_fusion.csv` | `e956a9a191af24c1b723dfd52eab05c9d3025c92bbc78035c9ec276e4b0b4f3a` | **K6** |
| `raw.csv`, `column_norm.csv` | unchanged (no F) | — |

**Label-free test metrics (F vs F_rrf)**

| Metric | raw + F | column norm + F |
|---|---|---|
| top-10 products replaced per query | 2.07 | 2.07 |
| queries whose top 10 changed | 18,871 | 18,831 |
| queries whose rank 1 changed | 4,164 | 3,988 |
| rank-1 excess duplicates F → F_rrf | 4,939 → 4,499 | 2,728 → 2,863 |

- The median RRF position of submitted top-10 items goes from 22 to 10, and the share of products outside RRF rank 100 from 17.9% to 7.3%.
- Rank-1 duplicates after column norm rose slightly (+135), as products RRF rates highly rose together across queries. This may be a source of loss, so it is read alongside the K5 result.

**Kaggle results (team-reported, 2026-12-01)** — [record](../reports/dnew_r3raw_kaggle_top300_rrf_20261201.json)

| # | Submission | Kaggle | Baseline | Difference |
|---|---|---:|---:|---:|
| K5 | column norm + F_rrf | **0.84570** | 0.83563 | **+1.01 pp** |
| K6 | raw + F_rrf | 0.83029 | 0.80138 (raw) | +2.89 pp |

- **K5 passed the adoption condition (+0.5 pp).** F_rrf is adopted as the default fusion and is the new best record.
- Column norm adds +1.54 pp on top of F_rrf (K5 − K6). On top of the old F, column norm and F together gave +3.43 pp over raw. RRF and column norm fix some of the same errors, but column norm is still needed.
- RRF's own share of K6's gain cannot be separated, since R3_RAW raw + the old F was never submitted; K5 answers that question.
- The test gain (+1.0 pp) is smaller than dev's +3.2 pp at 45%, and below the expected range (+1.5–3 pp), presumably because attachments and five reviews make the CE stronger on test.

**Next steps**
1. ~~P0b (three component ranks)~~ failed on dev (§4.4); F_rrf is kept.
2. When R2 and R3 test scores arrive, export with F_rrf (P1).

### 4.2 Dev outputs (recorded before Kaggle)

- 45% simulation: F vs F + RRF per arm; the §2.4 table must reproduce.
- Also check at 20% and 55% overlap that F + RRF is no worse than F, fitting once at 45%.
- Five-review dev: if R3_RAW five-review scores are unavailable, use the D_new e3 result (§2.4) as a reference.
- Label-free test metrics: top-10 replacements F vs F + RRF, rank-1 excess duplicates, and the RRF position distribution (median RRF position of items in the top 10).

### 4.3 Kaggle (pre-registered)

| # | Submission | Baseline | Question |
|---|---|---|---|
| K5 | R3_RAW Top-300, column norm + F_rrf | 0.83563 | does RRF rank add on test too |
| K6 | R3_RAW Top-300, raw + F_rrf (no column norm) | 0.80138 (raw) | how much it rises without column norm, and whether it overlaps with column norm |

- **Adoption condition:** K5 > 0.83563 + 0.5 pp. Within 0.5 pp, F_rrf stays the default because of the dev evidence, but it is not reported as an improvement.
- K6 is for interpretation: a large difference between K6 − 0.80138 and K5 − 0.83563 means RRF and column norm fix the same errors.

### 4.4 P0b: three component ranks

Run if P0 is adopted. Instead of the single RRF value, add the epoch 5 dense, BM25 and Stage 2 ranks (each `−log(1+rank)`, depth+1 if outside the list).
- First check whether component ranks for the 3-review probe queries are stored. If not, the three searches must be rerun with the probe queries; in that case report the cost and stop.
- Dev decision: a paired interval lower bound > 0 vs F_rrf in the 45% simulation. Submit to Kaggle as K7 only if it passes.

**Result (2026-12-01): failed, stopped.** The probe component ranks (`probe_{dense,bm25,stage2}_ranks.npz` in `docexp_s2rrf_probe_b0`, depth 500) were used. The feature is `−log(2+position)`, or `−log(depth+2)` outside the list. The share of candidates in each list is 94.2% dense, 55.6% BM25 and 80.5% Stage 2. Fitting was done once at 45%.

| Model | Overlap | F | F_rrf | F_comp (3) | F_rrf+comp | comp vs rrf | rrf+comp vs rrf |
|---|---:|---:|---:|---:|---:|---|---|
| R3_RAW | 20% | 0.634 | 0.664 | 0.666 | 0.667 | +11/−9, [−0.7, +1.1] | +10/−7, [−0.5, +1.1] |
| R3_RAW | 45% | 0.675 | **0.707** | 0.702 | 0.707 | +7/−12, [−1.4, +0.3] | +7/−7, [−0.7, +0.7] |
| R3_RAW | 55% | 0.695 | 0.724 | 0.718 | 0.723 | +7/−13, [−1.5, +0.3] | +6/−7, [−0.8, +0.6] |
| D_new | 45% | 0.655 | 0.689 | 0.692 | 0.690 | +13/−10, [−0.6, +1.2] | +11/−10, [−0.8, +1.0] |

- No combination has an interval lower bound above 0 vs F_rrf. The fixed RRF weights (0.5/0.2/0.3) already combine the three ranks almost optimally.
- R3_RAW's F_comp coefficients are dense 0.451, BM25 0.180 and Stage 2 0.109. Adding all three alongside RRF splits into RRF 0.245, dense 0.268, BM25 0.125 and Stage 2 0.018: no new information.
- The test component-rank cache check and the K7 submission are not done. F_rrf is kept as is.

## 5. P1: when R2/R3 test scores arrive

- Build column norm + F_rrf (F if P0 had not been adopted) for each of R2 and R3, with T from dev by the existing `temperature_for` rule.
- Submit raw first: R2 raw vs R3_RAW raw 0.80219 shows the net SSL effect, and R3 raw vs R3_RAW raw the effect of the column norm teacher.
- Compute the absorption metrics of §2.3 on R3 test. Absorption happened if excess duplicates fall clearly below 5,029 and the number of products column norm changes falls below 1.92.
- The final candidate is the arm with the highest column norm + F score; within 0.5 pp, the one better on dev.

## 6. P2: SSL round 2 (conditional)

**Condition to proceed.** Only if R3_RAW raw beats R2 raw by at least 0.5 pp. Below that, the net effect of test-query distillation is small; skip P2 and go to P4.

**Changes**
1. **The full pipeline as teacher.** The teacher score is the logistic score of column norm + F_rrf, bringing in RRF, text and time evidence that the CE alone could not see. D_new inputs have date prefixes, so the student can learn the time signal.
2. **All test queries.** R3_RAW used only 4,500 of 19,858 as groups. Round 2 sees every test query once per epoch: 18,000 supervised groups plus 19,858 test groups, about 2.1× the groups, about 5 hours of training per arm.
3. **Initialisation.** Start from the arm chosen in P1 (R3_RAW or R3).

**Arms**

| Arm | Teacher | Test groups | Comparison |
|---|---|---|---|
| S1 | raw `s/T` of the chosen arm | all | vs the chosen arm: the effect of widening test query coverage |
| S2 | full pipeline score | all | vs S1: the effect of changing the teacher |

**Conditions to keep**
- The R3 contract (§7 of the earlier document) applies unchanged: no dev product attachments, no reading of test gold labels, and so on.
- The teacher's F is fit on dev only; no pseudo-labels enter dev.
- When evaluating the student, F is refit on dev with the student's scores. If the student absorbs the RRF, text and time signals the teacher put in, F's coefficients shrink, so double counting corrects itself. Column norm's strength 2 is not refit, so a double-counting risk remains; Kaggle therefore gets submissions with and without column norm.

**Kaggle (pre-registered)**
- K8: S2 + F_rrf, without column norm
- K9: S2 + F_rrf + column norm
- The baseline is the best score of P0/P1; the adoption condition is +0.5 pp.

## 7. P3 and P4

- **P3, hard pseudo-labels from 5-vs-5 sibling pairs.** Among mutual-best pairs of test queries and training products, pairs with a large F score gap are used as positives. Attaching the training product's 5 reviews fills the 5-vs-5 condition missing from training. The labelled-product share of positives is matched to the estimated 45% overlap, with capped weights. Decided after seeing P2.
- **P4, final retraining.** Train 3 epochs from the tomaarsen initialisation on all 20k training queries with the final SSL setting. Dev cannot be used for evaluation afterwards, so F coefficients, T and method are fixed before retraining and applied unchanged. Proceed only if 9 hours of training and 8 hours of test scoring fit before the submission deadline.

## 8. Feedback requested from Codex

1. **The §2.4 leakage check.** Please check the training receipts of the Stage 2 Contriever and Stage 1 epoch 5 for whether the 2,000 dev queries were used for training, early stopping or checkpoint selection. If only for epoch selection, how optimistic could the dev gain be?
2. **Feature form.** Is a single `−log1p(RRF position)` enough? Would the RRF score itself or range dummies be better? Continuous choices are made only on the dev fit half.
3. **Fit on 3 reviews, apply on 5.** RRF coefficients fit on the probe (3 reviews) are applied unchanged on test (5 reviews). Is a path refitting on five-review dev better? Please consider that five-review dev has no overlap simulation.
4. **Order relative to column norm.** Currently column norm is applied to the CE only, then F. Is it worth adding the alternative of applying column norm to the F score as a pre-registered comparison?
5. **Cost-effectiveness of P2.** Which is better, all test groups (2.1× groups) or keeping 4,500? Under time pressure, is it fine to drop S1 and run only S2?

## Appendix A. How to reproduce

Everything was computed from local artifacts only, without printing review text.

| Section | Inputs | Computation |
|---|---|---|
| 2.2 | per-arm fit and assessment `scores.npz` (the runs in the §2.1 table), Stage 2 policy `configs/contriever_stage2_rrf.json`, probe `runs/docexp_s2rrf_probe_b0`, five-review `runs/docexp_s2rrf_five_candidates_20261127` | Feed the average of `logits_for(scores, visible)/T_arm` into `fusion_inputs(..., 1.0, "ce_text_time")`; `fit_fusion` on the fit half and `predict` on the assessment half. R3_RAW alone reproduces 0.668 / 0.675 |
| 2.3 | `runs/dnew_stage2_rrf_test_e3/scores.npz`, `runs/dnew_e3_r3raw_stage2_test_20261129/scores.npz` | `column_penalty(rows, scores, 50000, T)`; column norm = `scaled − 2·penalty`; sort with `np.argsort(-x, kind="stable")` |
| 2.4 (45%) | same as 2.2 | In the same computation, append `−log1p(order)` from the `order` returned by `fusion_inputs` at the end of the features. Compare with `paired_comparison(seed=42, 10000)` |
| 2.4 (five-review) | `runs/docexp_s2rrf_d_five/scores.npz`, the `rrf_rows.npz` above | Check row agreement. T=0.888; features are [CE rank, logit gap], optionally plus RRF. Cross-fit on two random halves with seed 42 |

## 9. Dev check of an independent-lineage ensemble (2026-12-02): failed

An epoch-2 CE of a different lineage (no document expansion; `probe_epoch_02_logits` of probe `docexp_s2rrf_probe_b0`) was combined with R3_RAW. The score is `(1−w)·logit_R3_RAW/T + w·logit_epoch2` (T=0.761, with epoch 2 as the reference scale), after which F_rrf was refit on the fit half. It was decided in advance that w is chosen by 2-fold CV within the fit half. Evaluation uses the 1,000 assessment queries. Script and results: `runs/ensemble_e2_r3raw_dev_20261202/`.

| Overlap | w=0 (R3_RAW F_rrf) | w=0.2 | w=0.35 | w=0.5 | w=0.5 vs w=0, 95% interval |
|---:|---:|---:|---:|---:|---|
| 20% | 0.664 | 0.665 | 0.658 | 0.655 | +18/−27, [−2.2, +0.4] |
| 35% | 0.684 | 0.685 | 0.678 | 0.670 | +14/−28, [−2.7, −0.1] |
| 45% | **0.707** | 0.703 | 0.699 | 0.691 | +15/−31, [−2.9, −0.3] |
| 55% | 0.724 | 0.716 | 0.712 | 0.701 | +13/−36, [−3.7, −1.0] |

- w=0 at 0.707 reproduces §2.4.
- CV on the fit half chose w=0.5 (0.688 → 0.696); on the assessment half it is −1.6 pp. The fit-side gain was noise.
- The two models' top 10s overlap by 4.9/10, so diversity is ample. The loss is on overlap queries (45%: 0.800 → 0.771): epoch 2 cannot read attached reviews and dilutes the sibling signal. Non-overlap queries barely change (0.631 → 0.625–0.633).
- **Conclusion:** diversity alone is not enough. An ensemble partner must read the same inputs as R3_RAW (document expansion, attachments) and be of similar strength. No such model exists now. The cost of training from scratch with another seed (P4) is not justified on ensemble grounds. No Kaggle submission.

## 10. Post-processing comparison: column norm on the final F_rrf score (pre-registered, 2026-12-02)

**Motivation.** Currently (K5) column norm is applied to CE logits and then F_rrf. When F_rrf reorders using RRF, text and time evidence, rank-1 duplicates that column norm had cleaned up reappear (§4.1a: 2,728 → 2,863).

**Variant B.** Inputs and the F fit are the same as K5 (R3_RAW, Stage 2 RRF Top-300, F_rrf coefficients as fit on dev). Only the order differs.
1. Compute the F_rrf logistic score s from raw CE logits (the same as K6 `raw_fusion` scores).
2. Apply column norm to s. The final score is `s/T_F − 2·log1p(softmax mass from other queries)`, with the existing strength 2.
3. T_F comes from the existing σ rule (`temperature_for`): dev fit half, 45% overlap, the top-30 standard deviation of non-attachable candidates compared with epoch 2. It is not chosen on public scores.

**Decision.**
- Reproduction check: the same script's variant A (existing method) CSV must match the K5 file in SHA-256.
- Dev reference: build the bank from only the 1,000 assessment queries and compare A and B. Its mass is far smaller than the test bank's (19,858), so only the direction counts.
- Label-free test metrics: rank-1 excess duplicates and top-10 replacements vs A.
- Kaggle K10: submit B only. Baseline K5 0.84570, adoption condition +0.5 pp; within 0.5 pp, K5 stays.

**Result (2026-12-02, before Kaggle).** Outputs are in `runs/cn_on_fusion_r3raw_top300_20261202/` (script `cn_on_fusion.py`, `summary.json`).
- Reproduction: the variant A CSV matches K5 and the F-only CSV matches K6 in SHA-256.
- T=0.761, T_F=1.404 (σ rule), strength 2.
- Dev (the 1,000 assessment queries as bank): column norm itself moves only +0.2–0.3 pp (45%: F 0.707, A 0.710, B 0.709). B vs A is +1/−2. The bank is too small to decide anything, as expected.
- Label-free test metrics: rank-1 excess duplicates are 4,499 for F only, 2,863 for A (K5) and **2,672 for B**. B changes 0.83 top-10 products per query and 2,357 rank-1s relative to A.
- Submission file K10: `B_fusion_then_column_norm.csv`, SHA-256 `9cd5a97743ddd6c5e9c445b285cd789e839feffb96dd6b28de13a4c063e16f83` (19,858 rows × 11 columns, 10 distinct products per row).

**Kaggle result (team-reported, 2026-12-02)** — [record](../reports/cn_on_fusion_r3raw_top300_kaggle_20261202.json)

| # | Submission | Kaggle | Baseline | Difference |
|---|---|---:|---:|---:|
| K10 | column norm after F_rrf | 0.84701 | 0.84570 (K5) | +0.13 pp |

- Below the adoption condition (+0.5 pp). **K5 stays as the adopted pipeline, and this is not reported as an improvement.**
- The direction is positive and rank-1 duplicates fell. Changing the order alone is worth about 0.1 pp, so there is little more to gain on this axis. Strength and T_F are not retuned on public scores.

## 11. Partial refit of F under the five-review condition (pre-registered, 2026-12-02)

**Motivation.** F_rrf is fit on the 3-review probe and used on 5-review test (§8 question 3). With 5-review queries the CE is stronger, so the relative weights of CE rank, logit gap and RRF rank may differ.

**Constraint.** Overlap cannot be simulated on five-review dev, because all five of a product's reviews are used in the query. So the coefficients of the sibling-review features (reference presence, text, time) cannot be learned from five-review dev.

**Scoring.** Run `score --kind five` with R3_RAW epoch 1 on aikusrv04 (6 TITAN Xp): run `dnew_e3_r3raw_stage2_five_20261202`, candidates `docexp_s2rrf_five_candidates_20261127` (Stage 2 RRF Top-200, 2,000 queries), fp32.

**Variant S (split fit).**
1. The coefficients of the 3 sibling-review features are taken from K5's F_rrf (3-review probe, fit at 45% overlap) and fixed.
2. Only the coefficients of the 3 non-sibling features (CE rank, logit gap, RRF) and the intercept are refit on five-review dev. Sibling features are 0 on five-review dev because there are no attachments, so the fixed sibling terms become constants and do not affect ranks. The same logistic loss and L2 are used, and T stays at K5's value (0.761).
3. On test, the refit non-sibling coefficients and the fixed sibling coefficients are combined. The order matches K5 (column norm on the CE, then F), so the only thing that changes relative to K5 is the coefficients.

**Dev decision (before Kaggle).** Split the 2,000 five-review dev queries into two halves with seed 42 and cross-fit. Compare S (non-sibling coefficients fit on five reviews) against K5's coefficients (fit on three reviews) unchanged, both applied to five-review dev queries. The pass condition is a paired 95% interval lower bound > 0; on failure, nothing is submitted to Kaggle.

**Kaggle K11 (if passed).** Submit column norm + F_S. Baseline K5 0.84570, adoption condition +0.5 pp.

**Result (2026-12-02, before Kaggle).** The scoring run is `runs/dnew_e3_r3raw_stage2_five_20261202` (aikusrv04, 6 TITAN Xp, 1 h 47 min, 745,002 pairs, scores.npz SHA-256 `632fc4f8…1230`, identical on server, locally and in the receipt), and the evaluation is in `runs/five_refit_r3raw_top300_20261202/` (`five_refit.py`, `summary.json`).

| 2,000 five-review dev queries | R@10 |
|---|---:|
| CE alone (R3_RAW) | 0.6475 |
| K5 coefficients unchanged | 0.709 |
| **S (half cross-fit)** | **0.7185** |

- S vs K5: +37/−18, +0.95 pp, 95% interval **[+0.25, +1.70]**. **Passes dev.**
- Final S coefficients (fit on all 2,000 five-review queries, standardised units): CE rank 0.596 → 0.389, logit gap 1.687 → 1.642, RRF 0.510 → 0.656, intercept −8.623 → −8.426; the three sibling features fixed. With five reviews, the fit trusts CE rank less and RRF more.
- On five-review dev, no gold candidate has an attached reference; every attached candidate is a training product, i.e. a wrong answer. So the fixed sibling coefficients act only on wrong answers.
- Reproduction: the same script's A CSV matches K5 in SHA-256.
- Label-free test metrics: S changes 1.09 top-10 products per query and 2,999 rank-1s relative to K5. Rank-1 excess duplicates **rose from 2,863 to 3,122**, as the larger RRF weight concentrated RRF-favoured products across queries. This may be a source of loss.
- So far, the test gain from retriever-side features has been about 1/3 of dev's. That puts the expected test gain at about +0.3 pp, possibly below the adoption condition (+0.5 pp).
- Submission file K11: `runs/five_refit_r3raw_top300_20261202/S_column_norm_fusion_five_refit.csv`, SHA-256 `9b13ba84130d7a8f27afea469bc440b0c6784401f75eb0a275fdd0a86cb901d1` (19,858 rows × 11 columns, 10 distinct products per row).

**Kaggle result (team-reported, 2026-12-02)** — [record](../reports/five_refit_r3raw_top300_kaggle_20261202.json)

| # | Submission | Kaggle | Baseline | Difference |
|---|---|---:|---:|---:|
| K11 | column norm + F_S (partial five-review refit) | 0.84147 | 0.84570 (K5) | **−0.42 pp** |

- +0.95 pp on dev (lower bound +0.25), but it dropped on test. **Rejected; K5 stays.**
- Interpretation: five-review dev has no overlap queries, while about 45% of test queries overlap, and on those the CE is much stronger than RRF thanks to attachments. Coefficients that lowered the CE-rank weight and raised RRF to suit non-overlap queries hurt the overlap queries. The rise in rank-1 duplicates (2,863 → 3,122) pointed the same way.
- Lesson: the relative weight of CE vs retriever must not be set on dev without overlap. The overlap-simulated fit on the 3-review probe is closer to the test structure. Retriever-side gains can not only shrink to 1/3 of dev but flip sign.
