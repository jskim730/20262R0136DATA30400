# Final pipeline and design rationale: dense retriever and reranker

Written 2026-12-04, updated 2026-12-09 (C_new added). In the report, post-processing gets one paragraph in the method and one row in the final results table. Kaggle scores are team-reported. The final best score was picked on the public LB. Dev numbers are exploratory results from a repeatedly used development set.

**Evidence strength**
- **Strong**: a comparison under the same conditions with one thing changed, and a query-paired 95% interval that excludes 0.
- **Medium**: a comparison exists, but other changes are mixed in or the interval includes 0.
- **Weak**: literature, design reasoning or diagnostic statistics only; no direct comparison.

## 0. Pipeline at a glance

```
Test query (five reviews)
 ├─ Stage 1 dense: Contriever-msmarco + LoRA, per-review token MaxSim → mean of the top 3 reviews per product
 ├─ Stage 2 dense: continued from epoch 5 above, re-mining the full catalog with the latest model (1+31 negatives)
 ├─ BM25 (k1=8, b=1, product title/store/features/description)
 └─ Weighted RRF (c=60; epoch5 0.5 / BM25 0.2 / Stage2 0.3) → Top-200 to 500 candidates
      └─ Cross-encoder: ModernBERT-base (public MS MARCO LambdaLoss checkpoint)
           ├─ first pass: listwise softmax CE, 1 gold + 7 negatives stratified by RRF rank range, 2 epochs (epoch 2)
           ├─ document expansion (D_new): train product documents get that product's training reviews with [YYYY-MM] dates, 3 epochs
           ├─ R2: negatives in ranks 1–10 replaced with D_new's own top-10 errors, 1 epoch of continuation
           └─ R2_FULL: the R2 recipe trained on train+dev 20k (final model)
                └─ post-processing (F: sibling-review time/text evidence + RRF rank → column norm)
```

| Step | Kaggle R@10 | Change |
|---|---:|---:|
| BM25 | 0.42149 | – |
| Contriever zero-shot | 0.41565 | – |
| Contriever fine-tuned (epoch 8, Top-3) | 0.56511 | +14.9 pp (vs zero-shot) |
| + BM25 RRF | 0.58193 | +1.7 pp |
| ModernBERT zero-shot (RRF Top-30) | 0.32218 | **−26.0 pp** |
| ModernBERT fine-tuned epoch 2 (RRF Top-200, CE only) | 0.71185 | +13.0 pp (vs RRF) |
| D_new e3 (Stage 2 RRF Top-200, CE only) | 0.78759 | +7.6 pp (includes candidate change) |
| R2 (CE only) | 0.80048 | +1.3 pp |
| R2_FULL Top-200 (CE only) | 0.81105 | +1.1 pp |
| R2_FULL Top-500 (CE only) | 0.80924 | −0.18 pp |
| R2_FULL Top-500 + post-processing (strength 2 / 3) | 0.85386 / 0.85768 | +4.462 / +4.844 pp |

The change from BM25 to R2_FULL pure CE mixes candidate generation, model training and input changes. The effect of fusion and column normalization on the same R2_FULL Top-500 candidates is in the last two rows.

## 1. Problem structure: three observations that shaped the design

1. **The task is telling apart products of the same kind.** At Stage 1 epoch 5, 557 (70.2%) of the 794 category-known top-1 errors shared the gold's leaf path; among failures ranked 11–200 it was 69.6%. So negatives must also be "similar products of the same kind" to give a learning signal (§2.4, §3.4).
2. **Candidate recall and top ranking are different bottlenecks.** At epoch 5, 772 queries had the gold in the Top-200 but outside the Top-10, and 147 outside the Top-200. So the retriever checkpoint is chosen by R@200 and ordering is left to the cross-encoder, a two-stage structure (§2.6).
3. **Candidate products with training reviews offer comparison clues.** The development evaluation simulated 45% of queries overlapping with training products. Under that condition the performance change depended on whether the gold's training reviews were attached and on the query format (§3.5). The real product overlap rate in the test set is unknown.

## 2. Dense retriever

### 2.1 Backbone: `facebook/contriever-msmarco` + LoRA

| Claim | Evidence | Strength |
|---|---|---|
| Among allowed checkpoints, a verifiable retriever fine-tuned only on MS MARCO | the instructor's rule (publicly verifiable fine-tuning data, no Amazon data); E5 v2 was ruled out | rule |
| Zero-shot is at BM25 level, so in-domain training is essential | zero-shot val R@10 39.15%, Kaggle 0.41565, BM25 0.42149 | strong |

LoRA (r=8, query and value) was chosen to train groups of five reviews × eight products within a 12 GB GPU budget. No capacity comparison was run (weak).

### 2.2 Per-review encoding + per-product Top-3 review aggregation

The five reviews are encoded separately, not concatenated. A product's score is the mean of the top 3 of the five review scores.

| Aggregation (val 2,000) | zero-shot R@10 | epoch 5 R@10 | epoch 5 R@100 | epoch 5 R@500 |
|---|---:|---:|---:|---:|
| max | 35.75 | 46.20 | 79.85 | 93.35 |
| Top-2 mean | **39.15** | 51.75 | 85.40 | 96.05 |
| **Top-3 mean** | 38.55 | **54.05** | **87.30** | **96.60** |
| mean of all | 37.60 | 53.25 | 86.40 | 96.45 |

- In the epoch-5 comparison, Top-3 was highest at every depth. With the same model and scores, changing only the aggregation raised R@10 by +7.85 pp over max. Top-3 was also used in training; this row re-aggregates the same scores.
- Interpretation: a single review covers only some aspects of a product (shipping, size, use). Max is vulnerable to a negative that one review happens to match, and the full mean is diluted by reviews unrelated to the product. Top-3 sits in between.

### 2.3 Token MaxSim (late interaction) and review-length normalisation

$m(r,d)=\frac1{|r|}\sum_i\max_j z_{ri}^\top z_{dj}$, with a 128-dimensional projection.

- Averaging over review tokens stops long reviews from entering the Top-3 merely by the size of their sum. This is design reasoning; no comparison was run (weak).
- **12/4 dense ablation:** on the same 2,000 held-out queries and catalog, epoch-5 MaxSim reached R@200 92.65% and pooled 88.95%. Pooled's −3.70 pp exceeded the pre-registered 1 pp threshold. R@10 also fell from 54.05% to 48.40%. The result is limited to that training/evaluation setup and a single seed. [dense ablation results](../reports/dense_ablation_category_pooled_20261204.json)

### 2.4 Loss and negative curriculum

The loss is $\mathcal L=\mathrm{CE}(S/\tau,0)+0.1\,\mathcal L_{q,path}+0.1\,\mathcal L_{d^+,path}$ with τ=0.05; a group is 1 gold + 7 negatives.

| Epoch | Random | BM25 | Dense/MaxSim | Same leaf path |
|---|---:|---|---|---:|
| 1–2 | 4 | 3 (ranks 31–100) | 0 | 0 |
| 3–4 | 2 | 2 (ranks 1–30) | 3 (frozen ranks 11–100) | 0 |
| 5–8 | 1 | 1 (ranks 1–30) | 2 (epoch 4 MaxSim top 20) | 3 (epoch 4 top 10) |

| val 2,000 | R@10 | R@100 | R@200 |
|---|---:|---:|---:|
| frozen | 40.60 | 77.60 | 85.45 |
| epoch 2 | 43.90 | 80.10 | 89.05 |
| epoch 4 | 42.75 | 77.65 | 85.30 |
| **epoch 5** (same-path and model-based hard negatives start) | **54.05** | **87.35** | **92.65** |
| epoch 8 | 54.85 | 86.55 | 91.50 |

- **Claim:** a curriculum from easy to hard negatives was effective. Right after same-leaf-path negatives were added, epoch 4 → 5 raised R@10 by +11.3 pp and R@200 by +7.35 pp. **Medium**: negative types, proportions and model-based rescoring changed at the same time, and there is no no-curriculum control.
- Observation 1 in §1 (70% of errors share the leaf) motivates same-path negatives. This link is the most persuasive narrative thread for the report.
- Listwise softmax CE with τ=0.05: a negative 0.05 below the gold gets a softmax numerator about 0.37× the gold's, and one 0.20 below gets 0.018×. So only negatives close to the gold receive gradient, which is the mathematical reason hard negatives are needed (weak, design reasoning).
- **12/4 category ablation:** at epoch 5 on the same 2,000 held-out queries, removing the auxiliary CE moved R@200 from 92.65% to 91.80% (−0.85 pp) and R@10 from 54.05% to 54.25% (+0.20 pp). With a single seed, no difference of 1 pp or more (the pre-registered threshold) was observed. [dense ablation results](../reports/dense_ablation_category_pooled_20261204.json)

### 2.5 Checkpoint selection: R@200, not R@10

| epoch 5 → 8 | new hits | new misses | change | 95% interval |
|---|---:|---:|---:|---|
| R@10 | 81 | 65 | +0.80 pp | [−0.35, +1.95] |
| R@100 | 21 | 37 | −0.80 pp | [−1.55, −0.05] |
| R@200 | 14 | 37 | **−1.15 pp** | **[−1.85, −0.45]** |

- Later training slightly improved top ranking (not significant) but significantly reduced candidate recall. Since a reranker follows, the retriever is chosen by R@200. **Strong**.
- The epoch-8 Top-3 Kaggle submission (0.56511) was a choice for a retriever-only submission. The two-stage pipeline uses epoch 5.

### 2.6 Stage 2 dense and hybrid candidates

| val 2,000 | R@10 | R@50 | R@100 |
|---|---:|---:|---:|
| BM25 | 39.15 | 66.90 | 77.25 |
| Stage 1 epoch 5 | 54.05 | 78.35 | 87.35 |
| Stage 2 epoch 4 (alone) | 50.25 | 73.30 | 83.30 |
| epoch 5 + BM25 RRF | 56.50 | 80.70 | 89.45 |

- **Adding BM25:** RRF raised R@200 from 92.65% to 93.75% and R@10 by +2.45 pp. Of the 147 golds missing from the epoch-5 Top-200, BM25's Top-100 recovered 44. On Kaggle, dense alone (epoch 8) scored 0.565 and RRF (epoch 5 + BM25) 0.582; the checkpoints differ, so this is indicative only. **Medium** (RRF weights were picked from 10 combinations on the same val).
- **Stage 2 dense (1+31 negatives, re-mined with the latest model) was worse alone** (R@10 −3.8 pp, R@100 −4.05 pp). But as a third RRF source it increased five-review dev candidate recall from 1,876 to 1,905 (R@200 93.8% → 95.25%). A source with lower standalone performance that makes different errors is still useful for candidate generation. **Medium**; framed as ensemble diversity.
- Ceiling of the candidate stage: five-review dev RRF R@200 is 95%, but the CE lifts golds at ranks 101–200 into the top 10 only about 22% of the time. The R@10 gain from more candidates works out to 1 pp or less. This is why later effort went to the reranker (**strong**, dev calculation).

## 3. Reranker (cross-encoder)

### 3.1 Why a cross-encoder, and why fine-tuning is essential

| Condition | Kaggle R@10 |
|---|---:|
| RRF candidate order as is | 0.58193 |
| LambdaMART (16 retrieval score/rank features) | 0.63379 |
| ModernBERT zero-shot (Top-30) | 0.32218 |
| SimLM zero-shot (Top-30) | 0.39107 |
| **ModernBERT fine-tuned epoch 2 (Top-200)** | **0.71185** |

- Public rerankers trained on MS MARCO do not transfer to "review bundle → product" matching: zero-shot is 19–26 pp below RRF, because the query and document formats differ from web search. **Strong**.
- The fine-tuned CE is +7.8 pp above LambdaMART on the same candidate system. On dev select 1,000 (RRF Top-200, candidate recall 93.2%) the epoch-2 CE reached R@10 0.694, against 56.5% for the same RRF on dev 2,000. This supports the need for direct interaction between review and product text, which learned combinations of retrieval scores (LTR) cannot provide. **Strong**.

### 3.2 Backbone: public ModernBERT-base LambdaLoss checkpoint

- **Long inputs:** a pair of five concatenated reviews and a product document runs to hundreds or thousands of tokens. In the zero-shot run, SimLM (512) truncated 474,077 of 595,740 pairs (79.6%); ModernBERT (1,536) truncated only 40,852 (6.9%). With document expansion (§3.5), the median pair of five query and five reference reviews is 1,214 tokens. An encoder with 8K positions was needed. **Medium** (the length measurements are strong, but the two models were not compared after fine-tuning).
- **Eligibility:** its public history shows training only on MS MARCO labeled lists, and at 150M parameters it can be trained and scored on a 12 GB TITAN Xp and an L4.
- **Gap:** there is no fine-tuned comparison with SimLM or Ettin, and SimLM was higher zero-shot (0.391 vs 0.322). So we do not claim ModernBERT is the better model; we describe it as "an allowed model that reads long inputs without truncation".

### 3.3 Loss: listwise softmax CE (group of 8)

- `cross_entropy(·, gold_index)` is applied to the group logits `[B,8]`. It belongs to the same family as the dense objective and maps directly onto the task structure of one gold per query (Recall@10, 1-of-N). Initialisation is the LambdaLoss checkpoint, starting from a score scale already ordered by MS MARCO ranking training.
- **Gap:** no direct comparison with pointwise BCE or LambdaLoss. Evidence strength is **weak** (design reasoning). This is priority ablation 1 in §6.

### 3.4 Negative design: rank-range stratification + self re-mining

The first-pass training draws its 7 negatives from RRF rank ranges: 3 from ranks 1–10, 2 from 11–30, 1 from 31–100 and 1 from 101–200. The aim is for training to see the same Top-200 distribution the CE sees at inference.

**One epoch of continuation from the same parent (epoch 2) (dev select 1,000, RRF Top-200):**

| Continuation | R@10 | vs initial | 95% interval |
|---|---:|---:|---|
| initial epoch 2 | 0.694 | – | – |
| RRF-stratified negatives unchanged (control) | 0.701 | +0.7 pp | [−0.2, +1.6] |
| **the CE's own top-7 errors only** | 0.674 | **−2.0 pp** | [−4.3, +0.3] |

- Using only the 7 most confusing products raises R@1 (0.343 → 0.378) but lowers R@10. Of those 126,000 negatives, 54,378 (43%) already scored above the gold, and for 5,848 queries all 7 did. We read this as an excessive push-away signal against near-identical products in the same leaf (candidates close to false negatives). **Medium**.

**One epoch of continuation from the same parent after D_new (half of the 45%-overlap dev evaluation, 1,000):**

| Arm | Negatives | CE R@10 | CE+F R@10 |
|---|---|---:|---:|
| D_new e3 | – | 0.655 | 0.655 |
| R1 | existing stratification unchanged (more training only) | 0.654 | 0.652 |
| **R2** | **only the 3 in ranks 1–10** drawn uniformly from D_new's own top-10 errors; other ranges kept | **0.662** | **0.675** |

- R2 vs R1: CE+F +2.3 pp, 95% interval **[+1.0, +3.7]**. More training alone (R1) gave nothing; the gain comes from replacing negatives. **Strong**.
- In the earlier epoch-2 experiment, the top-7-only model was 2.7 pp below RRF-stratified continuation from the same parent (95% interval [−5.0, −0.4]). After D_new, R2, which kept rank stratification and replaced only the top range, beat R1. The parent checkpoint and evaluation conditions of each comparison are stated separately.
- Kaggle: R2 raw 0.80048 vs D_new 0.78759 (+1.29 pp). R1 was not submitted, so this comparison includes the extra training.

### 3.5 Document expansion (D_new): attaching training reviews and dates to training product documents

Each training product's (18k) document is followed by `Reviews:` and that product's training reviews, each prefixed with `[YYYY-MM]`. When a test query's gold is a training product, the CE can read and compare against that product's training reviews directly.

**Shortcut prevention (methodological contribution):**
- If only the gold had attachments during training, the model would learn "candidate with attachments = gold" instead of content.
- So one of the 7 negatives is drawn uniformly, and **its attachment status is applied to the gold too**. With m attachable negatives, P(gold attached) = m/7, and the gold share among attached candidates is 12.57%, equal to the overall gold share of 12.5%. Attachment status alone carries no label information.
- The number of query reviews k is drawn from {2,3,4,5} (0.1875/0.375/0.1875/0.25). The remaining 5−k reviews are attached to the gold, and k=5 groups have no attachments at all. This keeps the model from forgetting the test format (five-review queries).

**Results — gains and costs together:**

| Evaluation (B0 = earlier epoch 2, same Stage 2 RRF candidates) | D_new − B0, CE only | 95% interval |
|---|---:|---|
| 45%-overlap dev, all 1,000 | **+8.0 pp** | [+5.5, +10.5] |
| └ 450 with the gold product's reviews attached | **+20.4 pp** | [+16.0, +24.9] |
| └ 550 without attachments | −2.2 pp | [−4.5, +0.2] |
| five-review dev 2,000 (no attachments, test query format) | **−5.75 pp** | **[−7.15, −4.40]** |

- In the pure-CE comparison of D_new and B0, R@10 was +20.4 pp on overlapping queries with attachments and −5.75 pp on the no-attachment five-review diagnostic. The compared models also differed in training conditions. The Kaggle rise from the early CE's 0.71185 to D_new's 0.78759 includes the change to Stage 2 RRF candidates, and each group's contribution on the test set is unknown. [D_new development evaluation](../runs/docexp_s2rrf_assessment/summary.json)

**C_new control (Kaggle, 2026-12-07).** C_new is trained with the same initialisation, training amount and query-length k distribution as D_new, with only attachments and dates turned off. Epochs were chosen by fused R@10 on the dev fit split (45% overlap, 1,000 queries): C_new epoch 2, D_new epoch 3. Both were scored on the same Stage 2 RRF Top-200 candidates (identical sha256).

| Comparison (same Stage 2 RRF Top-200) | C_new e2 | D_new e3 | D_new − C_new |
|---|---:|---:|---:|
| Kaggle, CE only | 0.69785 | 0.78759 | **+8.97 pp** |
| Kaggle, column norm → fusion (`ce_text_time`, strength 2) | 0.79433 | 0.82425 | **+2.99 pp** |
| dev fit 1,000, CE only: all | 0.545 | 0.645 | +10.0 pp |
| └ overlapping 450 | 0.533 | 0.778 | +24.4 pp |
| └ non-overlapping 550 | 0.555 | 0.536 | −1.8 pp |

- **Claim:** under the same training conditions, turning on attachments and dates raises test R@10 by +8.97 pp in pure CE, and +2.99 pp remains after post-processing. **Strong** (matched control, same candidates, single seed). The gap shrinks after post-processing because post-processing uses sibling-review evidence separately.
- **Clue to the cause of −5.75 pp:** on non-overlapping dev queries D_new is only 1.8 pp below C_new, whereas C_new is already weaker than B0: C_new's Kaggle pure CE of 0.69785 is below B0's 0.71185 on the earlier candidates. So we believe most of the −5.75 pp on the five-review no-attachment diagnostic comes from the training scheme that changed the k distribution, with attachment dependence a small share. **Weak**: the dev fit split has 3-review queries and was also used to pick epochs; there are no confidence intervals; and the Kaggle comparison with B0 uses different candidates. C_new was not scored on five-review dev, so the report states this only as a hypothesis.
- [C_new Kaggle record](../reports/cnew_kaggle_top200_20261207.json) · [epoch selection](../runs/docexp_s2rrf_selection_cnew/summary.json) · [C_new training record](../runs/docexp_c_new/summary.json) · [pre-registration](final_ablation_aws_runs.md)

### 3.6 Training amount, data amount and test-query SSL

| Comparison | Result | Interpretation | Strength |
|---|---|---|---|
| R1 (one more epoch from D_new) | dev CE+F 0.655 → 0.652 | more training alone gives nothing | strong |
| R3_RAW (R2 + soft distillation on test queries, raw teacher) | Kaggle raw 0.80219 vs R2 0.80048 (+0.17 pp) | observed gain below the pre-set +0.5 pp | medium |
| R3 (distillation from a column-norm teacher) | raw +0.66 pp, +0.12 pp after post-processing | small gain once post-processing is applied | medium |
| R2_FULL (18k → 20k training) | Kaggle raw 0.80048 → 0.81105 (+1.06 pp) | 11% more data helps on raw scores | medium (one seed) |

- R2_FULL's gain shrank to +0.08 pp after post-processing (Top-200, same order). Much of the raw improvement overlaps with what post-processing already did.
- The R3 family is summarised in one sentence as an attempt at self-training on test reviews. The numbers above are observed differences between submissions on the same Top-200.

## 4. Report claims and their evidence

- MaxSim had 3.70 pp higher R@200 than pooled in the matched epoch-5 experiment. The observed change from the category auxiliary loss was below the pre-registered threshold.
- Listwise CE is chosen on the basis of the task's one-gold-per-query structure. Same-condition comparisons with BCE/LambdaLoss and with a fine-tuned SimLM were not run.
- Development results for document expansion are reported with each evaluation's query review count, attachment condition and the fact that they compare B0 with D_new. The effect of attachments and dates is reported as +8.97 pp Kaggle pure CE against the matched C_new control (§3.5).
- The epoch 4 → 5 rise coincided with the switch to a training phase that includes same-leaf-path negatives; negative types, proportions and rescoring settings changed at once.
- Dev metrics used to choose RRF weights, aggregation and depth are reported as exploratory results.
- State that strength 3 (0.85768) was picked on the public LB.

## 5. Post-processing (abbreviated in the report)

| Step | Description | Kaggle contribution (representative) |
|---|---|---|
| F | logistic combination of sibling-review evidence (time distance, TF-IDF tail), CE rank and gap, and RRF rank; fit on the dev overlap simulation | +2.0 pp (R2_FULL Top-200 raw → +F) |
| Column norm | transductive correction that lowers products taken by many other test queries | +1.7 pp on top of F (F→CN, Top-200) |
| Candidate depth 500 | same post-processing, Top-200 → Top-500 | +0.6 pp |
| Sinkhorn assignment | enforces only a capacity-1 constraint | −1.4 pp, rejected |

The report body condenses this to one paragraph: after score fusion, column normalization is applied using the candidate scores of all test queries. The overall results table puts R2_FULL Top-500 raw → corrected (0.80924 → 0.85768) in one row. The candidate-depth comparison gives Top-200 raw 0.81105 together with strength 2 Top-200 → Top-500 (0.84771 → 0.85386).

## 6. Evidence gaps and priorities (to strengthen the report's claims)

Ranked by report value per cost. All use the existing split and dev select/assessment, pre-registered and compared once.

| Rank | Experiment | Question answered | Cost | Notes |
|---|---|---|---|---|
| (done) | ~~C_new control~~ | joint contribution of attachments and dates under the same training conditions | Kaggle 2026-12-07: pure CE +8.97 pp | §3.5. Scoring C_new on five-review dev is optional, needed only to test the hypothesis about −5.75 pp |
| 2 | **Reranker loss ablation**: listwise CE vs pointwise BCE | grounds for the loss choice in §3.3 | 1 epoch × 2 arms from the public checkpoint, ~2 h each (L4) + dev 1,000 scoring | same negatives and groups, only the loss changes |
| 3 | **Negative composition ablation**: random 7 / BM25 7 / RRF-stratified 7 | grounds for the stratified design | 1 epoch × 2 more arms (stratified reuses the existing run) | hardest-only already exists (−2.0 pp) |

Items 2 and 3 are design comparisons in the epoch-2 family. The MaxSim/pooled and category CE results are reported in §2.3–2.4.

## 7. Sources

- Dense: [contriever_maxsim_curriculum.md](contriever_maxsim_curriculum.md), [contriever_stage2_design_20261116.md](contriever_stage2_design_20261116.md) §2–3, `runs/contriever_aggregation_gpu_results/development_metrics.json`, `runs/contriever_hybrid_validation_20261117/comparison.md`
- Reranker choice and zero-shot: [reranker_candidates_20261118.md](../reports/reranker_candidates_20261118.md), [reranker_zero_shot_kaggle_20261119.json](../reports/reranker_zero_shot_kaggle_20261119.json), [modernbert_epoch2_kaggle_20261124.json](../reports/modernbert_epoch2_kaggle_20261124.json)
- Hardest-only continuation: `runs/modernbert_stage2_titan_dev_select/summary.json`, `runs/modernbert_stage2_hard_top7_20261124/summary.json`
- Document expansion: [document_expansion_ce_design.md](document_expansion_ce_design.md) §3, `runs/docexp_s2rrf_assessment/summary.json`
- R1/R2/R3: [dnew_followup_design.md](dnew_followup_design.md), [r3raw_followup_design.md](r3raw_followup_design.md) §2.1, `runs/dnew_continuation_dev_comparison_20261129/summary.json`
- All Kaggle results: [reports/experiments.csv](../reports/experiments.csv)
