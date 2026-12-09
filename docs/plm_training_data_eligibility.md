# Eligibility of pretrained models' training data

> A development-time record. Commands and `src/`/`scripts/` paths refer to the pre-cleanup layout (commit `5d73d4f`); linked files that no longer exist are in that history. For current usage, follow the [reproduction guide](reproduction.md).

Updated 2026-11-13 KST. **The instructor confirmed that the three MS MARCO checkpoints of SimLM, CoT-MAE and Contriever below may be used.** Other checkpoints are the team's review based on public material. The three approved models' performance in this project had not yet been measured.

## 0. Criteria (reflecting the instructor's 2026-11-13 answer)

| Case | Decision |
|---|---|
| The full fine-tuning dataset can be verified from public material and no separate Amazon review/product/search dataset was used | allowed |
| General web data such as MS MARCO may happen to include Amazon pages | not grounds for exclusion on its own |
| A separate Amazon review/product/search dataset was used for fine-tuning | not allowed |
| The full fine-tuning dataset cannot be verified from public material | eligibility not established |
| Pretraining data | the fine-tuning restriction above does not apply |

The same standard applies to hard-negative selection models and distillation teachers. The final report states the checkpoints used and the evidence for their training histories.

## 1. Models in use at the time

| Checkpoint | Decision | Evidence |
|---|---|---|
| `intfloat/e5-large-v2`, `intfloat/e5-base-v2` | **deferred (v2 fine-tuning history unverified)** | The [E5 paper](https://arxiv.org/html/2212.03533#S5.SS1) referenced by the [large-v2](https://huggingface.co/intfloat/e5-large-v2#training-details) and [base-v2](https://huggingface.co/intfloat/e5-base-v2#training-details) cards documents v1 training. The [author's reply](https://huggingface.co/intfloat/e5-base-v2/discussions/1) says v2's pretraining data grew in size and diversity. v2's full fine-tuning datasets and auxiliary model history cannot be verified from these sources. (E5 v2 was later ruled out.) |
| `Qwen/Qwen3-Reranker-0.6B` | **not allowed (cannot be verified)** | The [model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) has no training-data section. The labeled-data list in Table 6 of the [technical report](https://arxiv.org/abs/2506.05176) ends with ".etc". Synthetic data was generated from the non-public Qwen3 pretraining corpus, and reranker-only data is not disclosed separately. |
| `BAAI/bge-reranker-v2-m3` (pilot), `BAAI/bge-base-en-v1.5` | **deferred (per-checkpoint fine-tuning history needed)** | Table 1 of the [BGE-M3 paper](https://arxiv.org/abs/2402.03216) and [C-Pack](https://arxiv.org/abs/2309.07597) can inform a review of BGE-M3's training history. Each checkpoint's fine-tuning stage and auxiliary models must be checked separately. |
| `FacebookAI/roberta-base`, `microsoft/deberta-v3-base/large` (category SSL) | appears allowed | Checkpoints with only general pretraining (MLM or RTD). Announcement 1 mentioned RoBERTa directly. The final report cites each card. |

## 2. Earlier candidates

The table below predates the answer. Rows supported only by Amazon data appearing in contrastive pretraining are left without a final decision; if reconsidered, their fine-tuning data and auxiliary models must be checked.

| Checkpoint | Length | Decision | Evidence |
|---|---:|---|---|
| `nomic-ai/nomic-embed-text-v1.5` | 8192 | includes Amazon | Amazon Reviews and AmazonQA in the contrastive data in Table 7 of the [paper](https://arxiv.org/abs/2402.01613) |
| `Alibaba-NLP/gte-large-en-v1.5` (GTE family) | 8192 | includes Amazon | Amazon QA and Amazon reviews in Appendix A.1 of the [GTE paper](https://arxiv.org/abs/2308.03281) |
| `intfloat/multilingual-e5-*` | 512 | includes Amazon | AmazonQA and AmazonReview in "Misc. SBERT Data", Appendix A of [mE5](https://arxiv.org/abs/2402.05672) |
| `sentence-transformers/all-mpnet-base-v2` (all-* family) | 384 | includes Amazon | `amazon-qa-train-pairs.jsonl.gz` in [data_config.json](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/raw/main/data_config.json) |
| `sentence-transformers/multi-qa-*` | 512 | includes Amazon | 2,448,839 Amazon-QA pairs in the [card](https://huggingface.co/sentence-transformers/multi-qa-mpnet-base-dot-v1)'s training table |
| `jinaai/jina-embeddings-v2-base-en` | 8192 | cannot be verified | [paper](https://arxiv.org/abs/2310.19923) §5.1: "roughly 40 diverse data sources", unnamed |
| `ibm-granite/granite-embedding-english-r2` and reranker | 8192 | cannot be verified | IBM-internal paired data in §3.1 of the [paper](https://arxiv.org/abs/2508.21085) |
| `Snowflake/snowflake-arctic-embed-*` | 512 | cannot be verified | web search data sources not stated in §3.4 of the [report](https://arxiv.org/abs/2405.05374); initialised from E5 |
| `Alibaba-NLP/gte-modernbert-base`, `gte-reranker-modernbert-base`, `gte-multilingual-reranker-base` | 8192 | cannot be verified | no data list on the cards, only that they follow the GTE recipe |
| `facebook/dragon-plus-*` | 512 | cannot be verified | GTR-XXL among the teachers in §3.4 of the [paper](https://arxiv.org/abs/2302.07452); [GTR](https://arxiv.org/abs/2112.07899) was pretrained on 2B unnamed community QA pairs |
| `naver/trecdl22-crossencoder-*` | - | cannot be verified | empty README |
| `xpmir/cross-encoder-ettin-*-DistillRankNET` | - | cannot be verified | distillation teacher not stated |

Most public long-context embedding models either used Amazon data or their data could not be verified.
**For 8K inputs that clearly satisfy the rules, the safest path is to train directly from an MLM-only backbone (ModernBERT, Ettin) on MS MARCO and project data.**

## 3. Recommended bi-encoders

| Rank | Checkpoint | Max length | Training history (documented) | Caveats |
|---|---|---:|---|---|
| needs more checking (long) | [`joe32140/ModernBERT-large-msmarco`](https://huggingface.co/joe32140/ModernBERT-large-msmarco) | 8192 | base `answerdotai/ModernBERT-large` (MLM only); data `sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1` (11.66M MS MARCO triplets), CachedMultipleNegativesRankingLoss | negative selection models need checking (§5). No licence in the card body, and its introduction says "base", inconsistent with the base-model field. Card BEIR NDCG@10: FiQA 34.35, SciFact 63.66, TREC-COVID 77.49. |
| 1' (long, train directly) | [`answerdotai/ModernBERT-large`](https://huggingface.co/answerdotai/ModernBERT-large) or [`jhu-clsp/ettin-encoder-400m`/`1b`](https://huggingface.co/jhu-clsp/ettin-encoder-1b) | 8192 / 8K | MLM only. [ModernBERT paper](https://arxiv.org/abs/2412.13663) §2.2. Ettin publishes its training data under MIT ([paper](https://arxiv.org/abs/2507.11412)). | First train on the same MS MARCO data as above, then on project data. Costly, but we can record the entire history ourselves. |
| 2 (512) | [`facebook/contriever-msmarco`](https://huggingface.co/facebook/contriever-msmarco) | 512 | unsupervised contrastive pretraining on Wikipedia and CCNet, then MS MARCO fine-tuning; hard negatives mined by the first MS MARCO model. [Contriever paper, §4 and Appendix A.2](https://arxiv.org/html/2112.09118) | **Confirmed allowed by the instructor.** |
| 3 (MaxSim) | [`colbert-ir/colbertv2.0`](https://huggingface.co/colbert-ir/colbertv2.0) | 512 | MS MARCO passage; teacher `cross-encoder/ms-marco-MiniLM-L6-v2` (MS MARCO) ([paper](https://arxiv.org/abs/2112.01488) §3.2) | MIT. Late interaction needs a separate index. |

With per-review encoding, 1.2–1.6% of reviews exceed 512 tokens. 11.3% of products are truncated, mostly in the description ([length diagnostics](../reports/dense_lengths_20261104.md)).
For a bi-encoder, the benefit of 8K is mainly on the product side.

### 3.1 SimLM and CoT-MAE (added 2026-11-13)

Both start from BERT-base, **self-supervised pretraining on the MS MARCO corpus followed by MS MARCO fine-tuning**. No document mentions Amazon data.
Model cards alone are not enough evidence, so papers and GitHub READMEs are cited together.

| Checkpoint | Training history (documented) | Teacher | MS MARCO dev MRR@10 | License |
|---|---|---|---:|---|
| [`intfloat/simlm-base-msmarco-finetuned`](https://huggingface.co/intfloat/simlm-base-msmarco-finetuned) | BERT-base init, replaced-LM pretraining on MS MARCO passages; fine-tuned with BM25 negatives, mined negatives, then distillation ([paper](https://arxiv.org/abs/2207.02578) §§3.1, 3.2, 4.1; [GitHub](https://github.com/microsoft/unilm/tree/master/simlm)) | SimLM re-ranker: ELECTRA-base init, MS MARCO listwise training | 41.1 | MIT |
| [`intfloat/simlm-base-msmarco`](https://huggingface.co/intfloat/simlm-base-msmarco) | the pretraining stage above only; the README is empty, so the GitHub table ("pre-trained on MS-MARCO passage corpus") is cited | none | - | MIT |
| [`caskcsg/cotmae_base_msmarco_retriever`](https://huggingface.co/caskcsg/cotmae_base_msmarco_retriever) | MLM and context-MLM pretraining on MS MARCO documents from bert-base-uncased; two-stage fine-tuning with BM25 negatives, then its own mined negatives ([paper](https://arxiv.org/abs/2208.07670); [GitHub](https://github.com/caskcsg/ir/tree/main/cotmae)) | none (paper: "we do NOT use any enhanced methods") | 39.4 | weights unstated (code Apache-2.0) |
| [`caskcsg/cotmae_base_uncased`](https://huggingface.co/caskcsg/cotmae_base_uncased) | the pretraining stage above only ("trained with unsupervised MS-Marco corpus") | none | - | unstated |

Decision: **both MS MARCO retrievers confirmed allowed by the instructor.** When comparing them in the project, consider:

1. **Short training lengths.** The SimLM card example uses 32-token queries and 144-token passages, and CoT-MAE's pretraining span is 128 tokens.
   Our product inputs have a median of 280 and a p95 of 635 tokens (same BERT-uncased tokenizer family). Cutting at 144 would truncate most products.
   512 would be a length unseen in retrieval training, so 512 fine-tuning on our data would be needed. The maximum is also 512, as for E5.
2. **The pretraining corpus is MS MARCO only.** Zero-shot transfer to the review→product domain may be weak.
   CoT-MAE's BEIR average in Table 2 of the [query-as-context paper](https://arxiv.org/abs/2212.09598) is 0.417 (a reproduction by the same author group).
3. **BERT-base (110M).** Less capacity than E5-large (335M), but faster, leaving budget for more negatives or longer inputs.

`facebook/contriever-msmarco` can serve as a domain-transfer control. `intfloat/simlm-base-msmarco` and `caskcsg/cotmae_base_uncased` remain candidates for direct training from pretrained weights.

## 4. Recommended cross-encoders

| Rank | Checkpoint | Max length | Training history (documented) | Caveats |
|---|---|---:|---|---|
| 1 (long, train directly) | `answerdotai/ModernBERT-large` or `jhu-clsp/ettin-encoder-400m`/`1b` | 8K | MLM-only backbone | The existing design's 1,536-token pairs can be used as is, with the design document's loss and split. |
| warm start for 1 | [`tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce`](https://huggingface.co/tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce) | 8192 | ModernBERT-base + 82k pairs from `microsoft/ms_marco` v1.1, BCE; apache-2.0 | lightly trained example model; NanoBEIR mean NDCG@10 0.5048 |
| warm start for 1 | [`kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet`](https://huggingface.co/kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet) | 7999 | Ettin-1b + 78.7k from `microsoft/ms_marco` v1.1, ListNet | licence unstated; NanoBEIR R100 mean NDCG@10 0.5804 |
| 2 (512) | [`castorini/monot5-base-msmarco`](https://huggingface.co/castorini/monot5-base-msmarco) | 512 | T5-base: pretraining on C4 with a Wiki-DPR and GLUE/SuperGLUE mixture ([t5-base card](https://huggingface.co/google-t5/t5-base)); then 100k steps on MS MARCO passage | 512-token training inputs ([paper](https://arxiv.org/abs/2003.06713) §3.2). `monot5-3b-msmarco-10k` links a distillation paper on its card and needs separate checking. |
| 2' (512) | [`intfloat/simlm-msmarco-reranker`](https://huggingface.co/intfloat/simlm-msmarco-reranker) | 192 (card example) | ELECTRA-base init, listwise training on MS MARCO with negatives chosen by the SimLM retriever (SimLM paper §3.2, Fig. 2) | MIT; card dev MRR@10 43.8. `caskcsg/cotmae_base_msmarco_reranker` (card 43.9) does not state its initialisation checkpoint and needs an inquiry. |
| 3 (512, fast) | [`cross-encoder/ms-marco-electra-base`](https://huggingface.co/cross-encoder/ms-marco-electra-base) | 512 | base `google/electra-base-discriminator`, MS MARCO passage; apache-2.0 | `ms-marco-MiniLM-L12-v2` also used only MS MARCO, but its MiniLM base card only says it was distilled from "in-house UniLM v2", so the documentation is weaker. |

## 5. Checkpoints for further review

1. **`intfloat/e5-large` (v1).** §5.1 of the E5 paper states fine-tuning on MS MARCO, Natural Questions and SimCSE's NLI, reusing SimLM-mined hard negatives and reranker scores for MS MARCO and NQ. The SimLM paper lets the training procedure for both datasets be traced. In the team's judgement, its eligibility evidence is clearer than v2's. [E5 paper §5.1](https://arxiv.org/html/2212.03533#S5.SS1), [SimLM paper §§3.2, 4.1](https://arxiv.org/html/2207.02578)
2. **`intfloat/e5-large-unsupervised`.** The official card states these are the weights before supervised fine-tuning. Given the instructor's pretraining exception, it can be considered for direct fine-tuning, with the same prefix and mean pooling as the existing E5 code. [E5-large-unsupervised model card](https://huggingface.co/intfloat/e5-large-unsupervised)
3. **`joe32140/ModernBERT-large-msmarco`.** The negative selection models that produced the MS MARCO triplets must be checked by the same standard. [MS MARCO triplet data card](https://huggingface.co/datasets/sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1)

## 6. Impact on the project

- E5 v2 notebooks, the main E5 v2 vectors, weights and LTR caches, and the Qwen reranker paths were cleaned up. Earlier submission CSVs, metrics, run configs and input provenance records were kept.
- The BGE embedding preset needs its own eligibility check.
- The best submission at the time (LoRA E5 + BM25 fusion) was E5-v2 based. Switching to an approved model means retraining LoRA on that model and regenerating embeddings, candidates and fusion scores. The existing stage-two hard-negative pool's same-path/global-dense candidates were mined with E5-v2 LoRA embeddings, so they must be re-mined with an approved retriever before being used to train a new model. BM25 can serve as an independent control. [Stage-two pool record](../reports/hard_negative_stage2_20261110.md)
- The existing `preprocessing.json` normalises [UNK] spellings with the E5-base-v2 tokenizer. New Contriever training reads the [Contriever preprocessing output](../reports/preprocessing_contriever_20261114.md), whose three JSON files match the existing hashes.
- BM25 and the RoBERTa/DeBERTa category models are unaffected.

## 7. Proposed next steps

1. Compare the approved SimLM, CoT-MAE and Contriever with BM25 on the same inner 1,600 split, using Recall@10 and candidate Recall@200.
   For SimLM and CoT-MAE, measure product inputs at both 144 and 512 tokens.
2. Fine-tune the best bi-encoder through the existing LoRA training path, with each model's prefix and pooling stated in a new encoder config.
3. For the reranker, compare monoT5-base (512) and a ModernBERT/Ettin cross-encoder (1,536) on the same 200 candidates.
