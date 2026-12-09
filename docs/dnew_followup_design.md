# Experiments after D_new: moving column norm into training

> A development-time record. Commands and `src/`/`scripts/` paths refer to the pre-cleanup layout (commit `5d73d4f`); linked files that no longer exist are in that history. For current usage, follow the [reproduction guide](reproduction.md).

Written 2026-11-28 · design before implementation · for Codex review

This document summarises a discussion between the user and Claude. It compares two answers to the same question (proposals A and B) and recomputes the key claims from local artifacts. Unless marked otherwise, the numbers below were recomputed locally for this document. All Kaggle scores are team-reported. The earlier design is in the [document expansion CE design](document_expansion_ce_design.md) and its run guide (`docs/ModernBERT_document_expansion_run.md`, removed).

## 0. Instructions for Codex

1. **Feedback first.** Read the whole document and, before implementing, comment on the questions in §11 and anything else you disagree with. Reproduce the recomputed numbers of §2 yourself using the method in Appendix A.
2. **Implementation order.** Once the user approves the feedback, implement from Step 0 (§5). Confirm each Step's pass conditions before moving to the next.
3. **Rules to follow** (`AGENTS.md`)
   - No push or other remote updates.
   - Preserve the originals in `data/raw/` and `reference/` and verify them with `data/source_manifest.json`.
   - Do not print review text, summaries or rewrites, or send them to external LLMs. Logs keep only aggregates.
   - Shared implementation goes in `src/review_matching/`, with paths resolved from the project root.
   - Uploads and runs on the servers (TITAN aikusrv03 and aikusrv04) and AWS training happen after user approval.
4. **Reporting.** Record each Step's output paths, SHA-256 and pass-condition results. Actual Kaggle results go into `reports/` and `reports/experiments.csv` only after the user reports them.

## 1. Where things stand

| System | Candidates | Kaggle R@10 | Record |
|---|---|---:|---|
| ModernBERT epoch 2, pure CE | existing RRF Top-200 | 0.71185 | [record](../reports/modernbert_epoch2_kaggle_20261124.json) |
| above + column norm | same | 0.74347 | [record](../reports/modernbert_epoch2_postprocess_kaggle_20261126.json) |
| epoch 2 + F (`ce_text_time`, training-review IDF), without / with column norm | same | 0.77449 / 0.79897 | [record](../reports/overlap_submission_kaggle_20261127.json) |
| **D_new epoch 3, pure CE** | Stage 2 RRF Top-200 | **0.78759** | `same_checkpoint_raw.kaggle_recall_at_10` in the JSON is still `null`, and `experiments.csv` has no row; filled in Step 0 |
| **D_new epoch 3 + column norm** (T=0.8879816680611835, strength 2) | same | **0.81710** | [record](../reports/dnew_stage2_rrf_e3_kaggle_20261128.json) |

- Not yet done: **D_new + F**, the pre-registered comparisons 1–3 of the earlier design. The current `submit` does not accept `--stage2-test-run` (`src/review_matching/document_expansion.py:399`, pre-cleanup).
- Not available locally: the Stage 2 dev evaluation artifacts on TITAN aikusrv03, namely `runs/docexp_s2rrf_selection`, `docexp_s2rrf_d_fit_e2`/`_e3`, `docexp_s2rrf_d_assess`, `docexp_s2rrf_d_five`, `docexp_s2rrf_b0_five`, `docexp_s2rrf_probe_b0` and `docexp_s2rrf_assessment` (the default names in `scripts/docexp_stage2_titan.sh`). The column norm temperature comes from `docexp_s2rrf_assessment/summary.json` (SHA-256 `f7624b17…dde81`).
- Column norm gave +2.95 pp on D_new and +3.16 pp on epoch 2. D_new did not absorb the column norm effect.

**Goal.** Applying column norm to submission CSVs as post-processing is a last resort. The goal is to move its effect into the trained model, so that final inference is a per-query CE (+F). Test queries are used only for the semi-supervised learning (SSL) the instructor allowed.

## 2. Established facts

### 2.1 Column norm is effectively a fixed per-product penalty

The [implementation](../src/review_matching/postprocess/column_norm.py) turns query q's candidate scores into softmax weights `w_q(d)` of `s/T`. With `M_d = Σ_q w_q(d)` the mass product d receives over all test queries, the score becomes `s/T − 2·log1p(M_d − w_q(d))`.

- Replacing it with a pure per-product penalty `s/T − 2·log1p(M_d)`, without removing the query's own vote `w_q(d)`, leaves the top 10 the same on average for **9.973/10**.
- Column norm changes 2.057 products per query relative to raw; the pure per-product penalty changes 2.076.
- The per-query part (removing the query's own vote) affects ranks for about 0.03 products per query.
- **Conclusion:** column norm's effect is "a per-product offset that penalises products scoring high across many test queries". Individual competition between queries contributes almost nothing.

### 2.2 Concentration of D_new test scores (no labels)

| Metric | raw | column norm |
|---|---:|---:|
| Distinct rank-1 products | 14,748 | 17,152 |
| Rank-1 excess duplicates (Σ(frequency−1)), a lower bound on errors since golds are 1:1 | **5,110** | **2,706** |
| Maximum rank-1 frequency of a product | 12 | 5 |
| Share of top-10 slots held by products in the top 10 of 20+ queries | 6.7% | 0.0% |
| Share of rank 1 that is a labelled product (the 20k train+dev) | 65.5% | 62.2% |

- Labelled products make up 39.2% of all candidates, and 41.8% of rank 1 for epoch 2.
- 65.5% is plausible if overlap is around 45% and D_new finds siblings well, so it is weak evidence of an attachment bias.
- The 4,703 top-1 changes, 18,467 top-10 composition changes and 2.057 replacements per query match the [existing summary](../runs/dnew_stage2_rrf_kaggle_e3_column_norm_20261128/summary.json).

### 2.3 Confident pseudo-labels carry little column norm information

Mutual best is defined as follows. With d the rank-1 product for query q after column norm, the pair is mutual best if q is the test query with the highest raw logit among those having d as a candidate. Such pairs are automatically 1:1.

| Column norm gap between ranks 1 and 2 ≥ | Mutual-best queries | Share | Labelled-product share | Of which column norm changed rank 1 |
|---:|---:|---:|---:|---:|
| 0 | 8,525 | 42.9% | 63.9% | 1,068 |
| 0.5 | 6,619 | 33.3% | 66.5% | 249 |
| 1 | 5,190 | 26.1% | 66.8% | 56 |
| 2 | 3,216 | 16.2% | 66.1% | 0 |

Column norm's gain arises at the top-10 boundary of almost every query, whereas confident hard labels only repeat rank-1s that the raw CE already gets right. Moving column norm into the weights needs **soft distillation of the full teacher distribution**, not hard labels.

### 2.4 The training-query bank correction (proposal B item 1) is mostly a dev artifact

Using ModernBERT epoch 2, per-product mass was built from the in-sample logits of the 18,000 training queries (with forced gold insertion), and 1,000 five-review dev queries were reranked independently per query (T=1, strength 2). Proposal B's 0.694 / 0.725 / 0.717 reproduce exactly. Splitting the correction into the group mean by "is it one of the 18k training products" and the within-group difference gives:

| Correction | dev R@10 | Recovered / lost |
|---|---:|---:|
| raw | 0.694 | — |
| full training-bank mass (including training golds) | 0.725 | 40 / 9 |
| └ group mean only | 0.720 | 26 / 0 |
| └ within-group residual only | 0.702 | 24 / 16 |
| training-bank wrong-answer mass only | 0.717 | 34 / 11 |
| └ group mean only | 0.707 | 13 / 0 |
| └ within-group residual only | 0.701 | 26 / 19 |
| reference: column norm on a 1,000-query dev bank | 0.697 | 3 / 0 |

- Dev golds are never training products, so merely penalising training products as a group raises dev scores. Without the group effect, the gain is +0.7 pp at 26/19, which is noise.
- Group differences were compared in the same unit (mean `log1p` mass over candidate pairs). The training bank (wrong answers only, dev candidates) gives 0.386 for training products vs 0.287 for others, **+0.099**. The actual epoch-2 test-bank penalty (own vote removed) is 0.381 vs 0.362, **+0.019**. The training bank penalises training products about 5× more strongly than the test bank. The D_new test bank is 0.386 vs 0.305 (**+0.081**); the D_new training bank's difference is not yet known.
- On epoch-2 test, the training-bank correction reproduces only 43–45% of the products column norm brings in. The Spearman correlation of per-product mass is 0.32. As a substitute for the test bank, the training bank carries about half the information.
- 0.725 includes the mass training golds give to their own products. It mixes in the effect of uniformly penalising training products and is not used.

### 2.5 A column-wise loss cannot learn per-product offsets

Proposal B item 2 is a softmax over the gold query q⁺ and confusing queries q⁻ for the same product d: `L = −log softmax_{q∈G} s(q,d)[q⁺]`. This loss does not change when the same value δ_d is added to all of d's scores, so its gradient along δ_d is 0 (`Σ softmax − 1 = 0`). Per §2.1, column norm is exactly this per-product offset, so a column-wise loss does not directly learn column norm's main component.

- A column-wise loss can learn only query-specific interactions and query-side offsets, and query-side offsets do not affect row-wise ranks.
- Per-product offsets are learned only by **row-wise losses**: showing concentrated products often as hard negatives, or distilling the column norm teacher's row distribution.
- In addition, a column-wise loss applies only to the 18k training products that have gold queries; the 60% of the catalog that is unlabelled gets no signal.

### 2.6 Stability of column norm with fewer teacher candidates

Keeping only the Top-K in D_new raw order and recomputing column norm, the top-10 overlap with the original Top-200 result is:

- K=100: 9.897/10 on average, 89.8% of queries with an identical set
- K=50: 9.664/10 on average, 68.6% of queries with an identical set

A cascade that rescores test only on the teacher's Top-100 is acceptable, but the baseline is matched to the same depth (§8.3).

## 3. Review of the two proposals and decisions

Proposal A is Claude's first answer, and proposal B another answer the user brought.

| Item | Source | Decision | Reason |
|---|---|---|---|
| Measure D_new + F (± column norm) first | A and B | **accepted, Step 0** | CPU only; the unfinished part of pre-registered comparisons 1–3 |
| Apply the epoch-2 training-bank score table to D_new (C/D) | B | **rejected** | §2.4. Most of the gain is the training-product group effect, and the model and scale differ |
| Training-bank correction for D_new | B | **checked only as a by-product** | comes free from Step 1's training scoring; only the residual after removing group means is evaluated |
| 3 additional training arms (controls with matched updates and pairs) | B | **accepted** | because of earlier continuations (+0.7 pp n.s., −2.0 pp), a "just more training" control is needed |
| Arm 2: D_new re-mined hard negatives | B | **accepted (R2)** | row-wise, so it can learn the offsets of concentrated products |
| Arm 3: column-wise loss | B | **demoted to an optional arm (R4)** | §2.5 |
| Soft distillation on test queries (SSL) | A | **main arm (R3)** | §§2.1 and 2.3. Teaches column norm's per-product offset directly in the row direction, and also trains the unseen "5-review query + attachment" condition |
| Hard pseudo-labels (mutual best) | A | **deferred** | §2.3: little information. A separate experiment after R3 |
| Top-300 candidate expansion | B | **dev diagnostic only** | proposal B's dev numbers (1,936 at 300, 1,961 at 500) could not be checked because local `rrf_rows.npz` has depth 200. At most +1.55 pp, with about 8 hours of test cost |
| Adding candidates via training-review search | A and B | deferred | decided after the Top-300 diagnostic |
| D_new + B0 ensemble | A | deferred | five-review dev B0 and D_new scores are on the same candidates, so it can be checked on CPU first; low priority |
| GNN | A and B | deferred | §2.1 shows almost no individual cross-query signal. Stronger couplings (dual softmax, capped Sinkhorn) did worse before, and there is no labelled bank matching test density |

## 4. Experiment order at a glance

| Step | Content | Where | Expected time | Condition to proceed |
|---|---|---|---|---|
| 0 | D_new + F submission path, record raw | local CPU (+ copy TITAN artifacts) | a few hours | SHA-256 of raw and column norm CSVs reproduced |
| 1 | Score training-query Top-50 with D_new (no attachments) | aikusrv04, 6 GPUs | about 2 hours | completion, finite values, order checks |
| 2 | Continue training R1, R2, R3 (+ optional R4) | AWS L4 BF16 | about 2.2–2.5 hours per arm | smoke passes, per-arm receipts |
| 3 | dev evaluation, test scoring, Kaggle | TITAN FP32 / local | about 2.2 hours dev and 8 hours test per arm | §8 decision |
| 4 | dev Top-300 diagnostic (in parallel) | TITAN | about 0.5–1 hour | §9 criteria |

Throughput basis: the 7,086,626 D_new test pairs took 58,132 s on 6 TITAN Xp in aikusrv04 (122 pairs/s). The dev fit half, 209,229 pairs, took 1,284 s. D_new training took about 7,900 s per epoch on the L4.

## 5. Step 0: the D_new + F submission path

**Preparation.** Copy the 7 Stage 2 dev artifacts of §1 from TITAN to the local `runs/` and verify the SHA-256 chain of their `summary.json` files. Server access happens after user approval.

**Code changes**
- Change argument validation so `submit` mode accepts `--stage2-test-run` (`document_expansion.py:399`, pre-cleanup).
- `cohort(..., "test")` already supports `stage2_test_cohort`.
- Make the `submit` branch of `evaluate` check that the Stage 2 selection and assessment `stage2_rrf` policies match; currently only `assess` does.

**Outputs.** The existing `submissions()` (`document_expansion_evaluation.py:358`, pre-cleanup) builds `raw.csv`, `raw_fusion.csv`, `column_norm.csv` and `column_norm_fusion.csv`.

**Pass conditions (reproduction gate)**
- `raw.csv` SHA-256 equals `da2671dde42d6bf610399e837abac7cf2568628bbae1868a745edc0c6c172eea`.
- `column_norm.csv` equals `d58c06c7421f45dea9cd733b250592e38827f15b0b5b83a7facc1776eb469b21`.
- The temperature computed on dev equals 0.8879816680611835.
- On any mismatch, record the cause and stop.

**Units of F.** F's CE feature is defined in `logit/T` units from the dev fit onward (earlier design §7). F is fit on dev without column norm and applied on test to values after column norm. This mismatch has the same structure as the earlier 0.79897, so this time it is only recorded.

**Records.** Add the raw score (0.78759, user-reported) to `reports/dnew_stage2_rrf_e3_kaggle_20261128.json` and a raw row to `experiments.csv`.

**Kaggle (pre-registered)**
- K1: `raw_fusion.csv` vs 0.78759
- K2: `column_norm_fusion.csv` vs 0.81710

**Dev values to look at alongside.** In `docexp_s2rrf_assessment`, look at 45% `D_new_vs_D_new_pure`, five-review `D_new_vs_B0`, and the top-10 entry rate of attached wrong candidates. With the same dev scores, also compute a D_new + B0 ensemble once on CPU (z-score average, one weight chosen on the fit half). The ensemble becomes a follow-up candidate only if its confidence interval's lower bound exceeds 0.

## 6. Step 1: in-sample scoring of training queries with D_new

**New feature:** `score --kind train`.
- Target: the 18,000 training queries, 5 reviews (original order)
- Candidates: own gold + the first 50 of the mining cache = 51 columns
- All candidates are scored without attachments, matching the k=5 group condition in training.
- Scored in FP32; the output `scores.npz` holds `rows[18000,51]` and `scores`.
- Follows the existing shard, resume and receipt scheme.

**Uses**
1. Hard negatives for R2 and R3: the top 10 wrong answers re-sorted by D_new score, excluding the gold
2. By-product: the D_new training-bank correction
   - Use only wrong-answer mass, and only the residual after subtracting the means of the 18k training-product group and the rest. A Top-50 approximation.
   - Evaluated once on five-review dev (`docexp_s2rrf_d_five`).
   - Also report the D_new training bank's group difference alongside the D_new test bank's +0.081.
   - It becomes a Kaggle comparison candidate only if the confidence interval of the residual's dev gain exceeds 0.
3. Diagnostics: D_new in-sample R@10, wrong answers in the top 10 per query

**Scale.** 918,000 pairs, about 2 hours.

## 7. Step 2: three continuation arms

**Common conditions**

| Item | Value |
|---|---|
| Initialisation | D_new epoch 3 (`runs/docexp_d_new/epoch_03.pt`, SHA-256 `605bfa4f…fc3bd6`). The checkpoint exists only in the AWS and TITAN working paths, not locally; locally only the training receipts are inside `runs/dnew_stage2_rrf_kaggle_e3/aikusrv04_run_archive.tar.gz` |
| Training amount | 18,000 group slots × 1 epoch (8 pairs per group, 144,000 pairs) |
| Optimisation | AdamW, LR 5e-6, weight decay 0.01, 5% warmup, linear decay, effective batch 16 queries |
| Input | max_length 2048, the same pair encoder, dates, k distribution (0.1875, 0.375, 0.1875, 0.25) and m/7 attachment rule as D_new |
| Randomness | sampling epoch offset 3 (draws after the 1–3 used by D_new), seed 42 |
| Precision | BF16 training (L4), FP32 scoring (TITAN) |

Parent verification for continuation may conflict with the existing `training_run` spec comparison, because the parent is D_new at length 2048. A new path verifies via the parent receipts (`execution.json`, `summary.json`) and the checkpoint SHA, keeping the existing compatibility check.

**Arms**

| Arm | Training groups | Question |
|---|---|---|
| R1 | existing loss and sampler unchanged | the effect of simply training more |
| R2 | the negative range [ranks 1–10: 3] is replaced by 3 drawn uniformly from Step 1's D_new top-10 wrong answers; [11–30: 2], [31–100: 1] and [101–200: 1] stay from the existing RRF cache; duplicates are replaced from the same range | the effect of D_new re-mining; concentrated products appear often as row-wise negatives |
| R3 | the same training groups as R2 for 13,500 slots + 4,500 test groups (25%, chosen at random per epoch by seed) | soft distillation of the column norm teacher; R3−R2 is the net effect of SSL |
| R4 (optional) | R2 + 25% column-wise groups (13,500 training groups) | the net effect of a column-wise loss; per §2.5 expected to be close to R2 |

**R3 test group contract**
- **Teacher scores:** `runs/dnew_stage2_rrf_test_e3/scores.npz` (SHA-256 `005dc2ed…5a452`) with the same column norm as Step 0 applied: `c = s/T − 2·penalty` (T=0.8879816680611835).
- **8 candidates:** the teacher's rank 1 by `c` + range draws from ranks 2–200 (3 from 2–10, 2 from 11–30, 1 from 31–100, 1 from 101–200). Positions are shuffled.
- **Query:** the test query's 5 reviews (original order), with date prefixes as in D_new.
- **Attachments**
  - If the candidate is **an 18k training-split product (`retrieval.train`)**, attach one of the 3 bundles from `review_bundles` (seeded per query and product).
  - **Dev products (2k) get no attachment.** Attaching them would put dev reviews into training and contaminate dev evaluation. Test scoring does attach dev products, so a small distribution difference remains; it is recorded.
  - Other products stay unattached.
- **Loss:** `KL(p ‖ q)`
  - `p = softmax(c[8])`, `q = softmax(s_student[8] / T)`
  - test group weight λ=1, averaged over groups
  - the training-group loss stays the existing cross entropy.
- **Known difference:** the teacher score is the average of 3 bundles while the student sees one bundle. Accepted.
- **Boundary checks**
  - Test query reviews are never used as references.
  - Dev product reviews are never attached in any group.
  - No test gold labels exist (none are read).
- **Records:** teacher score SHA, T, the selected test queries, attachment counts and lengths per group.

**R4 column-wise groups (optional)**
- Product d is one of the 18k training products, and the gold query q⁺ is d's training query.
- The 7 confusing queries are training queries that wrongly put d in their top 10 in Step 1; if short, fill from an inverted index of the RRF cache.
- All queries use the same k, and d is **unattached**, because d's references are q⁺'s own reviews and sibling matching would be a shortcut.
- The loss is softmax cross entropy over the 8 queries.

## 8. Step 3: evaluation and decisions

### 8.1 Dev (no pseudo-labels)

- For each arm, score the 3-review fit and assessment probes and five-review dev on Stage 2 candidates. F is fit separately per arm.
- Comparisons: R1 vs D_new e3, R2 vs R1, R3 vs R2, (R4 vs R2).
- The decision criteria of the earlier design §5 apply unchanged:
  - a paired bootstrap 95% lower bound > 0 on the overall R@10 difference at 45%
  - a lower bound ≥ −0.010 on the no-sibling stratum difference
  - with the five-review diagnostic alongside
- R3's target effect (absorbing test-bank concentration) is not measured on dev. With epoch 2, column norm on a 1,000-query dev bank gave only +0.3 pp, while the same method gave +3.16 pp on Kaggle. So R3's dev decision checks **non-inferiority only**.

### 8.2 Label-free absorption metrics on test (recorded right after scoring, before Kaggle)

| Metric | D_new e3 baseline | If absorbed |
|---|---:|---|
| raw rank-1 excess duplicates | 5,110 | decreases |
| top-10 products changed per query when column norm is reapplied to raw (same T rule) | 2.057 | decreases |
| share of raw rank 1 that is a labelled product | 65.5% | recorded only |

The student model's T is recomputed with the existing `temperature_for` rule (dev fit half, ratio of the standard deviation of the top 30 logits among non-attachable candidates). T is not changed after seeing Kaggle results.

### 8.3 Test scoring

- R3 is always scored if non-inferior on dev. R2 only if it beat R1 on dev, and R1/R4 only if their dev result is best.
- Candidates are the Top-100 in D_new e3 raw order (cascade, about 3.5M pairs, about 8 hours).
- As a same-depth baseline, **D_new e3 column norm@100** is built locally; its top-10 overlap with the Top-200 result is 9.897/10.
- If budget allows, the single final candidate is rescored on the full Top-200.

### 8.4 Kaggle (pre-registered)

| # | Submission | Baseline | Interpretation |
|---|---|---|---|
| K3 | the chosen student model alone | 0.78759 | absorption rate = (K3 − 0.78759) / (0.81710 − 0.78759) |
| K4 | student + (F, if F helped in K1/K2) + column norm | max(0.81710, K2) | whether performance actually rises |

- Much of R3's absorption is **moving** column norm into the model, so the absorption rate alone is not reported as a performance gain. A real gain is claimed only when K4 beats its baseline. If public scores differ by less than 0.5 pp, the simpler configuration with dev evidence is chosen.
- **Final selection rule.** If the student alone (or student + F) is within 0.5 pp of student + column norm, the configuration without column norm becomes the final candidate, and inference is a per-query CE. Otherwise, column norm stays as a "transductive product prior" step at the `scores.npz` stage, and scores with and without it are both reported.
- Continuous values such as temperature, strength, λ and mixing ratio are not chosen on public scores (existing Kaggle principles).

## 9. Step 4: dev Top-300 diagnostic (in parallel)

1. Add a depth option to `prepare-stage2-five` to build the Stage 2 RRF Top-300 for the 2,000 five-review dev queries.
2. Check that the first 200 match the existing `runs/docexp_s2rrf_five_candidates_20261127/rrf_rows.npz` (SHA-256 `3a7e3749…6e3395c`) exactly for every query.
3. Score only ranks 201–300 with D_new e3 (about 200k pairs + attachments) and merge with the existing 200 scores.
4. Report the number of newly included golds, how many of them enter the top 10, how many existing golds are pushed out by the new candidates, and the net R@10.
5. **Condition for extending test:** score test ranks 201–300 only if the five-review dev net gain is at least +0.5 pp (+10 of 2,000). Otherwise stop and record the result.

## 10. Deferred

- **Hard pseudo-labels** (mutual best, gap ≥ 1, 5,190 queries): decided after seeing R3. If used, match the labelled-product share of positives to the estimated 45% overlap rather than 67%, and cap the weights.
- **SSL from scratch** (tomaarsen init + training + test groups, 3 epochs, about 8–9 hours): considered for the final candidate if continuation R3 is positive.
- **GNN:** reconsidered if, after applying the product prior and F, golds are still repeatedly swapped within specific groups of similar products.
- **Full 20k retraining:** done once after the design is final. Dev cannot be used for evaluation after retraining, so evaluation values are fixed before.

## 11. Feedback requested from Codex

1. **KL scale for R3.** The teacher `p` uses column norm scores `c`, and the student `q` the softmax of `s/T`. Would it be better to use 1 instead of T for the student, or a separate distillation temperature? Is λ=1 appropriate?
2. **R3 mixing ratio and sampling.** 25% (4,500) are drawn uniformly at random. Would weighting by teacher confidence, or favouring queries whose top 10 column norm changed, be better? Please assess the confirmation-bias risk too.
3. **Preventing dev leakage.** Is there a better approach than excluding dev product attachments from SSL groups? For example, is a control that also excludes dev product attachments from test scoring needed?
4. **Step 1 scoring conditions.** Is it sound to use top-10 wrong answers scored unattached at k=5 for training groups of every k? Is separate scoring under attachment conditions worthwhile?
5. **Continuation vs from scratch.** Earlier continuations were weak. Is it reasonable to compare the three arms by continuation and train only the final model from scratch?
6. **Cascade depth.** Is comparing Top-100 test scoring against a same-depth baseline (column norm@100) sufficient?
7. **Implementation risks.** Please point out where the receipt/fingerprint scheme (`training_run` spec comparison, `config_sha256` and `code_sha256` checks) might break when adding continuation from D_new as parent and `--kind train` scoring.
8. **Re-examining §§2.4 and 2.5.** If you disagree with the grounds for rejecting the training-bank correction or with the invariance argument for column-wise losses, please say so.

## Appendix A. How to reproduce §2

Only local artifacts are used, and no review text is read. The training product list uses only `item_id` from `data/processed/contriever/train_gold.json`.

| Section | Inputs | Computation |
|---|---|---|
| 2.1, 2.2, 2.3, 2.6 | `runs/dnew_stage2_rrf_test_e3/scores.npz` (`rows`, `scores` [19858,200]), `runs/dnew_stage2_rrf_test_candidates/test_candidates.npz` (`catalog_ids`) | Compute `scaled, penalty, mass` with `column_penalty(rows, scores, 50000, 0.8879816680611835)`. Column norm = `scaled − 2·penalty`; per-product prior = `scaled − 2·log1p(mass[rows])`. Sort with `np.argsort(-x, kind="stable")`. Mutual best checks whether, for column norm's rank-1 product d, the query with the column maximum of raw logits is the query itself. §2.6 recomputes on the matrix keeping only the raw-order Top-K |
| 2.4 | `runs/modernbert_train_epoch2_k200_titan12/train_candidates.npz` (`rows` [18000,201], column 0 is the gold), `train_epoch_02_logits.npz`, `runs/modernbert_stage2_titan_dev_select/initial_scores.npz`, `query_rows` from `execution.json`, `runs/modernbert_dev_rrf_top200_20261125/rrf_rows.npz` | Softmax over training rows (T=1). Wrong-answer mass is `bincount` over columns 1–200 only. Dev score = `logit − 2·log1p(mass[dev_rows])`. Group means are averages over dev candidate pairs split by whether the product is one of the 18k training products; the residual is penalty minus the group mean. Raw R@10 0.694 must reproduce |
| 2.4 test side | `runs/modernbert_test_epoch2_k200_3gpu/test_candidates.npz`, `test_epoch_02_logits.npz` | Average the T=1 column norm `penalty` split by whether the product is one of the 18k training products. The reproduction rate is the share of products column norm newly adds to raw's top 10 that the training-bank correction also adds |
