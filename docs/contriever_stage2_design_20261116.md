# Contriever Stage 2: experiment design based on earlier results

> A development-time record. Commands and `src/`/`scripts/` paths refer to the pre-cleanup layout (commit `5d73d4f`); linked files that no longer exist are in that history. For current usage, follow the [reproduction guide](reproduction.md).

> **Plan update:** the current plan, which prioritises performance gains, follows the Contriever Stage 2 performance improvement plan (`docs/Contriever_Stage2_performance_plan_20261116.md`, removed). The measurements in §§1–3 below remain valid. The cause-by-cause comparison runs in §§4–8 are kept as an earlier proposal and are not a required run list.

Written 2026-11-16 KST. **This is a design document; no new training or inference code was implemented.** Stage 2 here means a new experiment after the completed 8-epoch fine-tuning, distinct from epochs 3–4 of the existing curriculum.

**The recommended starting point is epoch 5's `best.pt`. First verify negative freshness and search scope separately; then improve the candidate boundary and discrimination among products in the same category.** Simply continuing training from epoch 8 is low priority.

## 1. Material checked and comparison conditions

- Results: the config, inputs, splits, summary, frozen ranks, six validation NPZ files, mining pools and checkpoints in `runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz`.
- Actual completion state: `smoke=false`, 18,000 train / 2,000 validation, 50,000 catalog, epochs 1–8 complete, 4,504 optimizer updates, FP32 training. The actual completion record and epoch-8 results take precedence over `until_epoch=6` in the config.
- `best.pt` is epoch 5, and all trained parameters are identical to `epoch_05.pt`. Each validation identity matches the corresponding checkpoint SHA-256.
- Metrics were recomputed from the saved gold ranks of every epoch. Query/catalog order, agreement between Top-300 and gold ranks, finite scores and candidate duplicates were verified.
- Processed catalog/train data, split hashes and the BM25 cache hash match the server results, as do all 7 originals in `data/source_manifest.json`.
- The training source was compared with the distributed ZIP. Three files differ in frozen-encoding diagnostics and progress logs, but the ranking loss, MaxSim, mining and negative sampling checked have the same meaning. The results archive has no run source snapshot or full training log, so not every server-side change or runtime detail can be confirmed retroactively.
- Raw review and product text was used only for local length calculations. Documents and analysis outputs contain aggregate statistics only.

Analysis numbers and hashes are saved in the [diagnostics JSON](../reports/contriever_stage2_diagnostics_20261116.json). The analysis script was `tmp/analyze_contriever_stage2_20261116.py`; it reads existing results and writes JSON without training or running new retrieval inference.

## 2. What the earlier training improved, and where it stalled

Figures are on the same 2,000 validation queries and 50,000 products, in %. Frozen is the earlier pooled raw-dot Top-3, while trained models use token MaxSim Top-3, so changes from frozen combine training and architecture changes.

| Model | R@10 | R@100 | R@200 | R@300 |
|---|---:|---:|---:|---:|
| Frozen Contriever | 40.60 | 77.60 | 85.45 | 89.50 |
| Epoch 2 | 43.90 | 80.10 | 89.05 | 92.00 |
| Epoch 4 | 42.75 | 77.65 | 85.30 | 88.25 |
| **Epoch 5** | **54.05** | **87.35** | **92.65** | **94.75** |
| Epoch 6 | 54.40 | 86.65 | 92.05 | 93.95 |
| Epoch 7 | 54.40 | 86.65 | 91.80 | 93.90 |
| Epoch 8 | 54.85 | 86.55 | 91.50 | 93.95 |

Epoch 5 is +13.45 pp R@10 and +7.20 pp R@200 over frozen, a solid baseline. In particular R@200 rose +7.35 pp from epoch 4 to 5, when the hard-negative phase began. Negative types, proportions and model-based rescoring changed together, though, so the rise cannot be attributed to same-path negatives alone.

Changes from epoch 5 to 8:

| Metric | Newly hit | Newly missed | Net change | Query-paired bootstrap 95% interval |
|---|---:|---:|---:|---:|
| R@10 | 81 | 65 | +0.80 pp | −0.35 to +1.95 pp |
| R@100 | 21 | 37 | −0.80 pp | −1.55 to −0.05 pp |
| R@200 | 14 | 37 | −1.15 pp | −1.85 to −0.45 pp |

Bootstrap: seed 42, 20,000 resamples, resampling both results of each query together. This is a post-hoc analysis on the validation set already used for checkpoint selection, so the intervals describe uncertainty in the observed change. They are not confirmatory statistics that correct for selection bias or training variation across seeds.

**In later epochs, candidate recall shrank while top ranks improved slightly.** Of the 37 queries newly lost from R@200, 32 were at ranks 101–200 at epoch 5 and the other 5 at 11–100. A rise in R@10 alone is not enough reason to adopt epoch 8.

## 3. Current weaknesses: separating observations from hypotheses

### 3.1 Gold in the candidates but not ranked to the top

Gold rank distribution at epoch 5:

| Gold rank | Queries | Meaning |
|---|---:|---|
| 1–10 | 1,081 | current final retrieval success |
| 11–100 | 666 | room to improve rank within candidates |
| 101–200 | 106 | recall at the R@200 boundary must be preserved |
| 201–300 | 42 | relatively near candidate misses |
| 301–50,000 | 105 | deeper retrieval failures |

**772** queries have the gold in the Top-200 but not the Top-10, and **147** outside the Top-200. With a reranker planned, much of the former can be left to it. Retriever Stage 2 prioritises reducing the 147 misses while keeping the existing 1,853 candidate hits. Without a reranker, R@10 would have to be a separate primary metric.

Of the 794 category-known top-1 errors, 557 (70.15%) share the gold's exact leaf path. Among failures at ranks 11–200, 268 of 385 category-known top-1 candidates (69.61%) share the leaf. So **telling the exact product apart from products of the same kind** is a central problem.

In contrast, among Top-200 misses only 38 of 81 known top-1 candidates (46.91%) share the leaf. So same-path negatives alone should not be expected to fix candidate misses; confusion outside the category must be addressed too.

Only 20,000 of the 50,000 catalog products have a category known from gold labels. These ratios are **conditional on candidates with known categories** and cannot be generalised to all errors. Validation gold categories were used only for this offline diagnosis.

### 3.2 Gap between the model's actual errors and the training negatives

Facts checked directly in the code and pools:

1. The pool for epochs 5–8 was built once with the epoch-4 checkpoint, and its identity matches that checkpoint.
2. Global candidates are re-ranked with MaxSim only within frozen pooled Contriever Top-100 ∪ BM25 Top-100. Per-query pool size: minimum 110, median 161, maximum 200.
3. The 2 global negatives are drawn from that pool's top 20, and the 3 same-path negatives from the fixed pool's top 10.
4. No positives, validation golds or duplicates were found mixed into the mining pools.

So the model may have **adapted to the fixed pool, or new high-scoring errors of the current MaxSim may lie outside it**. Without per-epoch train loss, margins, gradients or full-catalog train ranks of the current model, this cannot be confirmed as the cause.

The two hypotheses to test first in Stage 2: "does re-ranking the same candidates with the latest model help on its own?" and "does the search scope itself have to become the current model's full-catalog search?". The two changes are compared separately.

### 3.3 Some golds recovered by other retrieval signals were lost

- Of the 147 Top-200 misses at epoch 5, **49 are recovered by frozen Contriever's Top-200**.
- **44 are recovered by BM25 Top-100**. The two can overlap, so they are not added.
- Coverage of MaxSim Top-200 ∪ BM25 Top-100 is 94.85%. That is a union of up to 300 candidates and must not be called a 200-candidate result.

A policy that **keeps a budget of 200 unique products** was also computed from the saved candidates: take the head of MaxSim first, add non-duplicate products from BM25 Top-100 in order, and fill any shortfall from later MaxSim ranks.

| Candidate policy | Candidate R@200 | New hits / new misses (vs MaxSim 200) |
|---|---:|---:|
| MaxSim 200 | 92.65% | baseline |
| MaxSim 190 + 10 new from BM25 | 93.30% | +16 / −3 |
| **MaxSim 180 + 20 new from BM25** | **93.50%** | **+24 / −7** |
| MaxSim 150 + 50 new from BM25 | 93.35% | +37 / −23 |

The paired difference for 180+20 is +0.85 pp, 95% interval +0.30 to +1.40 pp. It was chosen by comparing three policies on the same validation set, and BM25 parameters were also influenced by earlier labeled development, so it is not an independent result or a reranker's final R@10.

This result is **a practical control for candidate supplementation**. Pure MaxSim gains from new fine-tuning and gains from a hybrid candidate policy are reported separately. Validation queries are not added to training, and no label-aware candidate insertion is done, just because BM25 found the gold.

### 3.4 Longer inputs are not recommended as the first experiment

Measured with exactly the same local tokenizer and serializer; lengths include special tokens.

| Epoch 5 slice | Queries | R@200 | Top-200 misses |
|---|---:|---:|---:|
| Gold product ≤384 tokens | 1,511 | 91.53% | 128 |
| Gold product >384 tokens | 489 | 96.11% | 19 |
| All five reviews ≤192 tokens | 1,372 | 91.25% | 120 |
| At least one review >192 tokens | 628 | 95.70% | 27 |

There is no evidence that truncated inputs fail more often. Short inputs may simply carry less information and have a different category mix, so this is not a causal conclusion that longer limits are useless. But **treating the main candidate misses as a truncation problem and starting with 512 tokens is low priority.**

Among Top-200 misses, the gold product's median original length is 188 tokens and the top-1 error's is 307; the error is longer in 68.03% of cases. MaxSim may get more chances to find token-wise maxima in long products. This hypothesis needs a train-only diagnosis matched on product length and category; it is not grounds for adding a length penalty right away.

### 3.5 Some areas are weak, but category-specific training weights are premature

Furniture: 219 queries, R@10 32.88%, R@200 80.37%, 43 misses. It is 10.95% of validation but 29.25% of the 147 misses. Kitchen & Dining: 1,148 queries, R@200 94.86%, 59 misses.

Furniture and short reviews are tracked as required Stage 2 slices. Oversampling a category right after seeing validation failures risks overfitting, so first check whether the same problem appears in the train queries' own full-catalog ranks and margins. Per-leaf validation samples are small, and settings are not tuned on per-leaf wins and losses.

## 4. Common Stage 2 conditions

Applied identically to all arms. The LR, budget and decision rules below are **starting values for experiments not yet run**.

| Item | Design |
|---|---|
| Starting checkpoint | epoch 5's `best.pt`; LoRA, token projection and both category heads loaded together |
| Split and input | existing train 18,000 / valid 2,000, seed-42 split, catalog 50,000, same hashes |
| Representation and scoring | shared Contriever + LoRA r8/alpha16/query,value; 768→128 token projection; query 5×192, doc 384; token L2 normalisation, review-token-mean MaxSim, Top-3 review mean kept |
| Loss | `CE(S/0.05, gold) + 0.1 L_query_path + 0.1 L_doc_path` kept |
| Number of negatives | 1 positive + 7 negatives kept; accumulation is not treated as in-batch negatives |
| Default composition | same-path 3, global 2, BM25 1, random 1 kept |
| Optimizer | fresh AdamW, LoRA LR 1e-5, projection/head LR 1.5e-4, weight decay 0.01 |
| Schedule | linear warmup/decay as before for at most 2 epochs, 10% warmup; effective batch 32, 1,126 updates in total |
| Memory | microbatch of 1 query, encode chunk 8, gradient checkpointing; start in the existing FP32 setting |
| Validation | full-catalog exact scoring at 0, 0.5, 1, 1.5 and 2 epochs; the same evaluation points for every new run |
| Selection | the pipeline's primary Candidate R@200, tie-break R@10; R@100, R@50 and MRR@10 also reported |
| Preservation | Stage 1 archive and config untouched; separate run, config, checkpoints, pools and logs for Stage 2 |

The LR is proposed at half the original starting LR to fine-tune a finished representation conservatively; it has not been verified as optimal. It is applied to every arm, so the mining comparison is not confounded with LR effects.

**This is not a matter of changing settings with the existing `--resume`.** The existing resume requires the same config identity and optimizer/scheduler state, and its 8-epoch schedule has ended. Stage 2 is a separate experiment that warm-starts only the weights and creates a new optimizer/scheduler. Interrupting and resuming Stage 2 itself must later restore optimizer, scheduler, scaler, RNG and progress. This warm-start feature is not implemented yet.

The tensor and gradient contract is unchanged. Conceptually: query tokens `[B,5,Lq,128]`, candidate tokens `[B,8,Ld,128]`, review scores `[B,8,5]`, final scores `[B,8]`, gold in column 0. The current code actually processes document chunks one query at a time. Ranking flows through the projection and shared LoRA, and the category losses through their heads and the shared LoRA. Mining runs in `eval/no_grad` and stores IDs, ranks, scores and identities; training scores are recomputed in train mode.

## 5. Minimal comparison: separating freshness from search scope

No experiment inherits another's training; **all start independently from the same epoch-5 weights**. Train query order, sampling seed, number of updates and evaluation points are matched.

| ID | Negative pool | Single main change | Question |
|---|---|---|---|
| **S0: continuation control** | existing epoch-4 pool, fixed | only the common Stage 2 optimizer/schedule | does more training at a low LR help by itself? |
| **S1: refresh within old sources** | existing frozen100 ∪ BM25100 and all same-path products rescored with epoch 5, fixed for 2 epochs | pool scored by a newer model than in S0 | is stale hardness ranking the bottleneck? |
| **S2: full-catalog mining** | a global pool from searching the full catalog with epoch 5 + the same same-path pool as S1, fixed for 2 epochs | wider global search than S1 | do errors outside the old candidate set matter? |

S1 and S2 keep the existing rule of drawing 2 from the global top 20 and 3 from the same-path top 10. S2 also saves the Top-200 over all eligible products as backup. BM25 and random policies are unchanged. Same-path products can also come from global/BM25 outside the same-path quota, so the actual composition is recorded separately.

Filters are applied during search or refilled from sufficient depth: the 2,000 validation golds, the query's own gold and duplicate IDs are excluded. Ranks in the full catalog including the query's own gold may be computed for train diagnostics but are never put in the negative pool. Category supervision still uses only train gold product labels; the remaining products' categories are not filled from validation labels or guesses.

**Run order:** first score the common train probe and build the S1 pool. Compare S0 and S1, then run S2. If resources are limited, the minimal comparison of the core change is S0 vs S2, but then any gain cannot be attributed to freshness or search scope specifically.

If S1 beats S0 and S2 beats S1, both bottlenecks are supported. If only S1 helps, the evidence for the cost of full search is weak. If S2 does not help either, check scoring/aggregation and auxiliary losses before mining more often or adding negatives.

### Train-only diagnostics to record before mining

Select a fixed, category-stratified set of 1,024 train queries and record its hash. This probe is training data, not a generalisation evaluation.

- The share of epoch 5's current global top 20 present in the existing pool, and the replacement rate of the same-path top 10.
- For each source: p10/p50/p90 of `S(gold) − S(negative)`, the share of negatives above the gold, unique negatives, the actual same-path share and fallback counts.
- Performance by train gold rank range (≤10, 11–100, 101–200, >200) and distributions by category and length.
- Raw and weighted ranking/query-CE/doc-CE values, and each loss's gradient norm and cosine on the shared LoRA, measured on the same small probe batches. Influence is not judged by magnitude alone.
- High-scoring other IDs are not automatically called false negatives. Count products with identical or near-duplicate text, and keep the task's exact-ID gold policy. No soft labels, positive relabelling or score-threshold exclusion without evidence.

## 6. Further experiments, one at a time depending on results

### S3: replace the pool with a fresh one every epoch

Run this if S2's first epoch improves but in the second the margin difficulty drops sharply and R@200 regresses. Restart from the same starting weights, initial pool and schedule as S2, and refresh the global and same-path pools with the current model **only at the end of Stage 2 epoch 1**. Since the first epoch is identical, the effect of refreshing in the second epoch can be isolated. Refreshing runs on a fixed schedule, and failing validation queries are never used as mining input.

### S4: learning from diverse competitors at the Top-200 boundary

Tests the observation that 32 of 37 lost queries were previously at ranks 101–200. From the same pool, seed and initial weights as S2, change **only where the 2 global negatives are drawn**:

- Existing: 2 from current global ranks 1–20.
- Alternative: 1 from ranks 1–20 + 1 from ranks 21–200.

Same-path 3 / BM25 1 / random 1 stay the same. The hypothesis is that easing the concentration on the very hardest negatives exposes the model to competitors at the search boundary. It has not been established that the loss at the R@200 boundary was caused by this sampling. Easier negatives may hurt item discrimination, so R@10, R@100 and same-path margins are watched together.

### S5: contribution of category CE in Stage 2

The primary experiments keep query/doc CE at 0.1. Products in the same leaf share the same category CE target, so it gives no direct item-discrimination signal, but it may help the general representation and category boundaries.

If same-path ranks stall even with fresh negatives, or category gradients persistently conflict with ranking gradients, compare **both at 0.1 vs both at 0** with the winner's fixed pool. Turning both branches off tests whether the auxiliary objective as a whole is needed. Only if that helps, add query-only/doc-only removal to isolate the cause. Higher head accuracy alone is not claimed as a retrieval improvement.

### S6: review aggregation and length bias (low priority)

First check, in train-only score analysis, whether the gold's two reviews outside the Top-3 help discriminate errors. If needed, compare Top-3 vs Top-5 mean with the same checkpoint on the **full catalog**, and train only promising aggregations under identical conditions. Re-ranking the saved Top-300 alone cannot evaluate the full recall of a new scoring. Per-review scores and selection frequencies are not in this archive, so no conclusion is drawn now.

For product length, first check error margins matched on same-path and length bins. Until then, no arbitrary doc-length penalty, token filtering or IDF weighting is added. Query length 192→256 and doc length 384→512 remain separate follow-up ablations.

## 7. Success criteria and cost

The first goal is **to improve pure MaxSim Candidate R@200 beyond epoch 5's 92.65% while preserving existing hits**. The hybrid 180+20 at 93.50% is a control line for practicality against added cost and is not mixed into pure-model checkpoint selection.

- Each evaluation records R@10/50/100/200/300, MRR@10, new hits/new misses and rank-bucket movement. The 106 queries previously at ranks 101–200, short reviews and Furniture are tracked as fixed diagnostic slices. Training sampling is never tuned on these validation IDs.
- The winner is chosen by full-validation R@200, then R@10 on ties. The proposed practical promotion threshold, set in advance, is at least +0.5 pp over baseline (a net gain of 10). This is not an expected-performance or significance criterion. If the gain is small or the CI includes 0, the setting stays an exploratory candidate.
- Also compare with S0 at the same budget. Even if R@200 rises, any loss in R@100 or R@10 is stated, and final adoption is confirmed by the actual reranker's full-query R@10, counting queries whose gold was missing from the candidates as failures.
- Every experiment's maximum budget is fixed at 2 epochs. A rule that stops a run when the primary metric is below that run's epoch-0 baseline at two consecutive 0.5-epoch evaluations can be applied to all arms. In that case the actual number of updates is reported and runs of equal length are also compared. The winner alone is never trained longer at will.
- Only promising settings are repeated with Stage 2 training seeds 43/44 alongside the control. **Split seed 42 and the saved split stay fixed**; only the optimisation/sampling seed changes. Changing the current single seed as is could also change the split, so the two must be separated in future code. This measures follow-up training variation conditional on the same Stage 1 checkpoint; seed generalisation of the whole pipeline requires retraining from Stage 1.
- The existing validation set has been used repeatedly, so final numbers are called development results. A stricter independent check would retrain from Stage 1 on a new split. Holding out queries already used for training and evaluating the existing checkpoint on them is not independent validation.

Full train mining is 18,000 × 50,000 = **900 million query-product scores**, about 9× the scoring of validation's 2,000 × 50,000 = 100 million. Encoder reuse, transfers and token-length differences mean the wall time is not simply 9×. The full score matrix need not be stored; the existing block scorer only needs to keep the Top-200 and the required gold ranks.

The FP16 product-token cache peaks at about 4.58 GiB as before. A CPU catalog cache with block transfers is an alternative, but memory and time must be measured on the real TITAN Xp 12 GB path. Keeping token counts and 7 negatives in the initial design avoids a large rise in training peak memory. S3's repeated full mining is only worth its cost once S2 improves and pool staleness is evidenced. No GPU work was run while writing this document.

## 8. Recommended conclusion and references

**The design to implement first is an epoch-5 warm start + the same loss/Top-3/7 negatives + full-catalog hard-negative mining with the latest model.** S0/S1/S2 separate the effects of plain extra training, freshness and search scope. After that, compare S4's spread of global difficulty and S5's removal of category CE individually as needed. Add S3's repeated mining based on cost and staleness diagnostics. These results give no priority to longer inputs, larger models or more LoRA capacity.

Mining high-scoring errors from the current model to reduce the gap between training and inference negative distributions is conceptually in line with the [ANCE paper](https://arxiv.org/abs/2007.00808). This design uses exact MaxSim over a 50,000-product catalog with refreshes at epoch boundaries, so it does not reproduce ANCE's asynchronous ANN implementation.

The [ColBERTv2 paper](https://arxiv.org/abs/2112.01488) combines late interaction with denoised supervision. Stage 2 does not add a new teacher or distillation by default: there is no evidence that current failures stem from label noise, and the project would have to verify the full fine-tuning history of any teacher or miner separately. The first experiments can be completed with the existing Contriever, BM25 and the provided training data alone.

The existing model builds on the MS MARCO checkpoint from the [official Contriever repository](https://github.com/facebookresearch/contriever); the project's combination of mean-token MaxSim, review Top-3, category CE and LoRA is its own method. No claim is made to reproduce the paper's baseline performance.

Still unconfirmed: per-epoch train loss, actual gradient conflicts, per-review contributions and the candidate replacement rate of new full-catalog train mining. So **the late R@200 drop and the error distribution are observed facts**, while **pool staleness, narrow candidate search, category CE interference and length bias remain hypotheses to be separated by experiment**.
