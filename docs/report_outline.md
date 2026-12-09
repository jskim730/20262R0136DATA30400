# DATA304 final report: outline plan

The English report is built around two questions. Can five reviews put the right product among the candidates out of 50,000? And among the similar products found, can the right one be ranked in the final top 10? Candidate generation answers the first question; reranking and error analysis answer the second.

The report uses the required template and stays within 8 pages in English. The page allocations below are an editing proposal that includes figures, tables and references. An overall framework figure, the training process, a Kaggle Recall@10 comparison with the three course methods, and success and failure cases are mandatory. [assignment guidelines, pp. 1, 5–6](../reference/final_project.pdf)

## Sections and page allocation

| Section | Pages | Topic | Figures/tables |
|---|---:|---|---|
| Abstract | 0.25 | One paragraph: finding products from reviews, candidate retrieval and reranking, and the final **Kaggle public leaderboard Recall@10 of 0.85768**. | none |
| 1. Introduction | 0.50 | Introduce the gap between review and catalog wording, and the difficulty of telling apart models or specifications among products of the same kind. Explain how these two problems led to the retrieval and reranking designs respectively. | refers to Fig. 1 |
| 2. Task, Data, and Evaluation | 0.75 | Define five reviews and one gold product per query, a 50,000-product catalog, 20,000 training queries and 19,858 test queries. After the checkpoint-source paragraph below, distinguish the 18k/2k development split from final 20k training. State that the denominators of candidate Recall@K and final Recall@10 are the number of queries in the respective evaluation set. | metric definitions in the text |
| 3. Model and Prediction Method | 1.75 | **3.1 Hybrid Candidate Retrieval**: combining BM25 with two Contriever rankings. **3.2 Review-Aware Reranking**: ModernBERT pair scoring and the final prediction, with score fusion and column normalization in one paragraph at the end. | Fig. 1 |
| 4. Training Process | 1.25 | A **Data Preparation** paragraph on catalog cleaning, document fields, review input format and length limits. **4.1 Dense Retriever Training** links per-review MaxSim, Top-3 aggregation, and the retrieval and category losses. **4.2 Reranker Training** covers listwise softmax and hard-negative re-mining; **4.3 Review Expansion and Full-Data Training** covers separating query and attached reviews and the final 20k training. | Fig. 2 |
| 5. Experimental Results and Ablations | 1.75 | **5.1 Main Kaggle Results** compares the course methods, intermediate models and the final model. **5.2 Retriever and Reranker Ablations** analyses review aggregation, retrieval scoring, checkpoints and negative sampling. | Tables 1–2 |
| 6. Case Study and Discussion | 0.75 | For one success and one failure on held-out queries, follow the gold rank through each stage and the distinguishing clues. Relate the gains and costs of document expansion to whether training reviews are attached and to the evaluation conditions. | Table 3 |
| 7. Conclusion | 0.25 | One sentence each on what was learned about candidate recall and top-rank ordering, plus one limitation observed in the cases. | none |
| References | 0.50 | Cite the papers for the retrieval and reranking methods used and the training records of the exact initial checkpoints. | none |

**Total allocated: 7.75 pages.** 0.25 pages are left to adjust figure/table placement and line breaks in the template.

### English paragraph for Section 2

Place it right after the dataset description, before the metrics are defined, under the paragraph heading **Data sources and model checkpoints**.

> We used only the course-provided data for task-specific training. We initialized the dense retriever from `facebook/contriever-msmarco` and the reranker from `tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss`. The published training descriptions identify MS MARCO as the fine-tuning dataset for both checkpoints and list no separate Amazon product dataset.

Cite both sources on the last sentence. Keep the instructor's confirmation for Contriever and our review of ModernBERT's public training record separate, each with its own evidence. [Contriever paper](https://arxiv.org/abs/2112.09118) · [ModernBERT model card](https://huggingface.co/tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss#training-details) · [project eligibility review](plm_training_data_eligibility.md)

### Section 4 Data Preparation paragraph

- HTML, whitespace and duplicate catalog phrases are cleaned with rules. A product document concatenates the non-empty `title`, `store`, `features` and `description`. [preprocessing check](../reports/preprocessing_contriever_20261114.md) · [ModernBERT input format](modernbert_aws_finetuning_design.md)
- The dense retriever encodes each of the five reviews separately. ModernBERT test queries concatenate the five reviews in their original order, and a candidate document is expanded when its product has training reviews. In the early ModernBERT Top-30 length diagnostic, 40,852 of 595,740 pairs (6.86%) exceeded the 1,536-token limit. The final document-expansion model's input cap is 2,048 tokens. [length diagnostic](modernbert_aws_finetuning_design.md) · [document expansion config](../configs/modernbert_document_expansion.json)

## Figures

**Fig. 1. Overall framework for review-to-product matching.** Five reviews and product metadata on the left. The product rankings from BM25, Stage-1 Contriever and Stage-2 Contriever are merged by weighted RRF. On the right: Top-500 candidates → ModernBERT → score fusion and per-product column normalization → final 10 product IDs. Document expansion for products with training reviews is drawn with dashed lines. Make **50,000 → 500 → 10** stand out. The caption states that column normalization is transductive inference using the candidate scores of all provided test queries; the assignment guidelines allow use of the provided test reviews. [assignment guidelines, p. 5](../reference/final_project.pdf) · [pipeline rationale](pipeline_rationale_dense_reranker.md) · [final inference setup](reproduction.md)

**Fig. 2. How training examples are constructed.** The left panel lists the MaxSim scores of five reviews against one product and shows picking and averaging the three highest-scoring reviews for that product. The right panel shows one query with one gold product and seven negatives and marks the group-level loss. Show the path by which negatives scored highly by the previous model enter the next training groups, and the distinction between query reviews and reviews attached to documents. [training design](pipeline_rationale_dense_reranker.md)

## Results and case tables

**Table 1. Main Kaggle leaderboard results.** The scores below are team-reported values tied to submission files. The frozen and fine-tuned Contriever rows also differ in aggregation. The dense-only submission used epoch 8, and hybrid RRF combined epoch 5 with BM25. From the early ModernBERT to D_new, document expansion, the training recipe and the Stage-2 RRF candidates changed together. The following rows show, in order, continuation training with negative replacement and final 20k training. Strength 3 of the final 0.85768 was picked on the public leaderboard; the baseline strength 2 Top-500 score is 0.85386. [per-submission log](../reports/experiments.csv) · [hybrid submission record](../reports/contriever_hybrid_kaggle_20261119.json) · [final configuration comparison](../reports/dnew_r2full_kaggle_20261204.json)

| Method | Kaggle Recall@10 |
|---|---:|
| BM25 | 0.42149 |
| Frozen Contriever, Top-2 review aggregation | 0.41565 |
| Fine-tuned Contriever, epoch 8, Top-3 | 0.56511 |
| BM25 + Contriever epoch 5 with RRF | 0.58193 |
| Hybrid retrieval + LambdaMART | 0.63379 |
| Fine-tuned ModernBERT with listwise ranking, Top-200, epoch 2 | 0.71185 |
| D_new, Top-200, reranker score only | 0.78759 |
| R2, Top-200, reranker score only | 0.80048 |
| R2_FULL, Top-200, reranker score only | 0.81105 |
| R2_FULL, Top-500, reranker score only → fusion + column normalization | 0.80924 → **0.85768** |

**5.1 interpretation paragraph.** On the same Top-500 candidates and checkpoint, applying fusion together with column normalization added +4.844 pp. Widening the candidates from Top-200 to Top-500 lowered pure CE from 0.81105 to 0.80924 and raised the strength-2 final score from 0.84771 to 0.85386; normalization was recomputed for each candidate width. R3-family self-training on test reviews was also tried. On the same Top-200, R3_RAW's pure CE was +0.171 pp over R2, short of the pre-set +0.5 pp threshold. [final configuration comparison](../reports/dnew_r2full_kaggle_20261204.json) · [R3 comparison](r3raw_followup_design.md)

**Table 2. Ablations on retrieval and reranker training.** Panel A is the dense experiments on 2,000 held-out queries. The two comparisons in panel B each use 1,000 queries; each row states its evaluation set and starting model. Brackets are query-level paired bootstrap 95% intervals. [dense ablation](../reports/dense_ablation_category_pooled_20261204.json) · [aggregation and checkpoint comparison](pipeline_rationale_dense_reranker.md) · [R1/R2 comparison](../runs/dnew_continuation_dev_comparison_20261129/summary.json) · [Top-7 negatives comparison](../runs/modernbert_stage2_titan_dev_select/summary.json)

| Panel | Comparison | Result and point to make |
|---|---|---|
| A. Review aggregation | max → Top-3 mean, same epoch-5 scores | R@10 46.20% → 54.05% (+7.85 pp). Top-3 was also used in training. |
| A. Checkpoint selection | epoch 5 → 8 | R@200 92.65% → 91.50% (−1.15 pp [−1.85, −0.45]). Grounds for prioritising R@200 when choosing pre-reranking candidates. |
| A. Dense scoring | MaxSim → pooled, epoch 5 | R@200 92.65% → 88.95% (−3.70 pp). The candidate-recall difference exceeded the pre-registered 1 pp threshold. |
| A. Category supervision | auxiliary loss on → off, epoch 5 | R@200 −0.85 pp, R@10 +0.20 pp. No difference of 1 pp or more was seen with a single seed. |
| B. Targeted hard-negative mining | continuation from the same D_new, R1 → R2, simulated 45% overlap | Replacing only negatives in the top-rank range raised CE+F R@10 from 65.2% to 67.5% (+2.3 pp [+1.0, +3.7]). |
| B. Hardest-only sampling | a separate epoch-2 continuation experiment, initial model → Top-7 negatives only | R@10 69.4% → 67.4% (−2.0 pp [−4.3, +0.3]). RRF-stratified continuation in the same experiment reached 70.1%, +2.7 pp [+0.4, +5.0] over Top-7. |

**Table 3. Successful and failed matches.** Pick cases from actual held-out predictions and fill in the columns below. State the 18k model and the number of candidates evaluated in the caption; the final 20k model also trains on the dev queries. [evaluation split and full training](final_ablation_aws_runs.md)

| Case | Observable attribute | Closest competing product | Gold rank after retrieval | Gold rank after reranking | Interpretation |
|---|---|---|---|---|---|
| Success | attribute that helped identify it | candidate that differs from the gold on that attribute | actual rank | actual top-10 rank | which clue explains the rise in rank |
| Failure | attribute shared or hard to tell apart | candidate ranked above the gold | actual rank or outside candidates | actual rank or not scored | whether the candidate was missed or failed to enter the top 10 after reranking |

**Section 6: limits of document expansion.** In a pure-CE comparison on the same Stage-2 RRF candidates, D_new beat B0 by **+20.44 pp** on the 450 attached-gold queries of a 3-review development evaluation assuming 45% overlap. In a separate 5-review development evaluation (2,000 queries, no attachments) it was **−5.75 pp [−7.15, −4.40]**. The two evaluations differed in review count and attachment condition, and B0 and D_new also differed in training setup. C_new's three training checkpoints and a CPU smoke run were checked, but no full matched-control evaluation result is available, so whether attachments/dates or the training query-length distribution explain the drop remains unconfirmed. [D_new development evaluation](../runs/docexp_s2rrf_assessment/summary.json) · [C_new pre-registration](final_ablation_aws_runs.md)
