# Cross-encoder reranker candidates that meet the data rules

Survey date: 2026-11-18 KST. Public model cards, papers, Hugging Face config/tokenizer settings and commit histories were checked. The performance numbers below are as published by the authors, not measured in this project.

Given the project's input structure, we recommend **testing ModernBERT-base LambdaLoss first, with the SimLM reranker as a short-input control**. The Ettin MS MARCO models are extension candidates, but size or release date alone does not show an advantage.

## 1. Data rules applied

Based on the instructor's 2026-11-13 answer recorded in the [project eligibility document](../docs/plm_training_data_eligibility.md):

- The full fine-tuning dataset must be verifiable from public material.
- Models fine-tuned on separate Amazon review, product or search datasets are excluded.
- This fine-tuning restriction does not apply to general pretraining. The mere chance that general web data such as MS MARCO contains Amazon pages is not grounds for exclusion.
- The same standard applies to hard-negative mining models and distillation teachers.
- "Eligible" below is our review judgement based on public training histories. It does not mean the instructor approved each reranker checkpoint individually. The earlier approval of the SimLM retriever is kept separate from the reranker judgements.

## 2. Size, input/output and release date

Input length is for the **whole pair: query + document + special tokens**, not a separate budget per text. M = million, B = billion parameters.

| Candidate | Parameters | Layers / hidden size | Pair input length | Raw output | First weight upload (KST) |
|---|---:|---|---:|---|---|
| [ModernBERT-base LambdaLoss](https://huggingface.co/tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss) | 149.6M | 22 / 768 | 8,192 | `[B,1]` score | [2025-03-17](https://huggingface.co/tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss/commit/ae76f331d304ebf398288c9e941b7fcc9f68bca5) |
| [ModernBERT-base BCE](https://huggingface.co/tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce) | 149.6M | 22 / 768 | 8,192 | `[B,1]` score | [2025-02-12](https://huggingface.co/tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce/commit/e616b2bde37943cac99a759517d1526deb55a0e5) |
| [Ettin-400M ListNet](https://huggingface.co/bansalaman18/reranker-msmarco-v1.1-ettin-encoder-400m-listnet) | 395.8M | 28 / 1,024 | 7,999 | `[B,1]` score | [2026-01-01](https://huggingface.co/bansalaman18/reranker-msmarco-v1.1-ettin-encoder-400m-listnet/commit/880428f1afd2d916dcf237d75234b0b39f710243) |
| [Ettin-1B ListNet](https://huggingface.co/kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet) | 1.031B | 28 / 1,792 | 7,999 | `[B,1]` score | [2025-09-27](https://huggingface.co/kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet/commit/864f7b3d7e192dc70104e6fc1ec8835e0a9effc3) |
| [SimLM reranker](https://huggingface.co/intfloat/simlm-msmarco-reranker) | ~109M | 12 / 768 | 512 by architecture, trained at 192 | `[B,1]` score | [2022-08-11](https://huggingface.co/intfloat/simlm-msmarco-reranker/commit/315af1b65e20cdf94ec1982fe01c8cd2ceab30a6) |
| [MS MARCO ELECTRA-base](https://huggingface.co/cross-encoder/ms-marco-electra-base) | 109.5M | 12 / 768 | 512 | `[B,1]` score | [2021-01-03](https://huggingface.co/cross-encoder/ms-marco-electra-base/commit/33dbf065fc93022d0842b82287cbaa6e25a438be) |
| [monoT5-base](https://huggingface.co/castorini/monot5-base-msmarco), encoder–decoder alternative | ~220M | encoder 12 + decoder 12 / 768 | 512 (training and default tokenizer) | one step `[B,1,32128]` → relevance `[B]` | [2020-05-24](https://huggingface.co/castorini/monot5-base-msmarco/commit/49e544d0d6fc1a2afaafd96e99cdb5ec75f11ead) |

Release date here means **the earliest verifiable weight commit**, not an official launch date. Older repositories sometimes carry a blanket API `createdAt` of 2022-03-02, which we did not treat as a release date. The weights may have been distributed elsewhere before the upload.

The numbers can be traced to the saved public metadata/configs (`reranker_candidates_20261118_sources.json`, removed in the cleanup). SimLM's size is rounded to ELECTRA-base scale and monoT5 uses the paper's usual 220M; the rest are Hub parameter counts.

For the encoder candidates, the tensor flow is:

`input_ids [B,L] → hidden states [B,L,H] → classification head logits [B,1] → final scores [B]`

The hidden sizes 768/1,024/1,792 are internal dimensions; a reranker returns one relevance score per pair. Depending on model and library settings a sigmoid may be applied to the logits. The ModernBERT LambdaLoss and Ettin configs store a Sentence Transformers sigmoid setting, so raw logits and `predict()` outputs must not be confused. There is no evidence that these values are calibrated as probabilities for this project.

monoT5 is not a pure encoder-only cross-encoder. Query and document are fed together, and the score is the softmax over only the `true`/`false` logits at the first decoder step. T5's 512 is the training setting and default input limit, not a structural cap like BERT's absolute position embeddings. [monoT5 paper](https://aclanthology.org/2020.findings-emnlp.63.pdf)

## 3. Data eligibility evidence and characteristics

| Candidate | Verified fine-tuning history | Judgement and characteristics |
|---|---|---|
| ModernBERT LambdaLoss | ModernBERT-base MLM backbone → 399,282 query/doc_ids/labels lists from `sentence-transformers/msmarco`, LambdaLoss | Eligible. A labeled-list form of the original MS MARCO triplets, distinct from teacher-score data. Combines a ranking loss, long inputs and a relatively small model. [model card](https://huggingface.co/tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss), [dataset subsets](https://huggingface.co/datasets/sentence-transformers/msmarco#dataset-subsets) |
| ModernBERT BCE | ModernBERT-base → 82,326 pairs from `microsoft/ms_marco` v1.1, binary cross-entropy | Eligible. A lightly trained warm start/control. Its data and training settings also differ from the LambdaLoss model, so comparing the two checkpoints is not a loss-only ablation. [model card](https://huggingface.co/tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce) |
| Ettin 400M/1B ListNet | Ettin MLM backbone → 78,704 query lists from `microsoft/ms_marco` v1.1, ListNet | Eligible. Per the public cards, label-based training without a distillation teacher. 400M for 5 epochs, 1B for 1 epoch. The derived checkpoints' licences are unstated, distinct from the MIT backbone. [400M card](https://huggingface.co/bansalaman18/reranker-msmarco-v1.1-ettin-encoder-400m-listnet), [1B card](https://huggingface.co/kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet) |
| SimLM reranker | ELECTRA-base → MS MARCO listwise training; the paper states the mining path via BM25 and its own MS MARCO retriever | Eligible. Despite the name, the reranker backbone is ELECTRA-base, not the SimLM retriever. Strong published MS MARCO results. Trained at pair length 192, so long review bundles need length-adaptation checks. MIT. [paper §3.2, Table 13](https://arxiv.org/html/2207.02578) |
| ELECTRA-base | general ELECTRA-base discriminator → MS MARCO passage ranking | Eligible. A simple 512-token baseline, Apache-2.0, with published V100 speed figures. [model card](https://huggingface.co/cross-encoder/ms-marco-electra-base) |
| monoT5-base | general T5-base → MS MARCO passage, 100k steps | Eligible candidate. The official model card and paper agree on the path. Useful for comparing an encoder–decoder approach. For domain transfer the authors recommend a separate 10k checkpoint, so the 100k results below are not carried over to it. [model card](https://huggingface.co/castorini/monot5-base-msmarco) |

ModernBERT's long-input efficiency comes from local/global attention, RoPE and unpadding. A maximum length of 8K alone does not mean this reranker was trained well on long review bundles. [base model card](https://huggingface.co/answerdotai/ModernBERT-base)

## 4. Published performance

All figures are author-published, on a 0–1 scale. Results from different setups are not ranked against each other by number alone.

| Model | Evaluation setup | Published figure | Interpretation |
|---|---|---|---|
| ModernBERT LambdaLoss | NanoBEIR, 3 sets (MS MARCO/NFCorpus/NQ), R100 | mean nDCG@10 **0.6329**, NanoMSMARCO MRR@10 **0.6690** | Gold forced into candidates (`always_rerank_positives=true`); not full MS MARCO dev MRR. [card](https://huggingface.co/tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss#evaluation) |
| ModernBERT BCE | NanoBEIR_mean on the card, older evaluator | mean nDCG@10 **0.5048** | Evaluation settings are not fully aligned, so this is not the effect size of LambdaLoss. [card](https://huggingface.co/tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce#evaluation) |
| Ettin-1B ListNet | same 3 NanoBEIR sets, R100 | mean nDCG@10 **0.5804**, NanoMSMARCO MRR@10 **0.5889** | Gold forced into candidates. Published numbers give no reason to think 1B beats the smaller ModernBERT. [card](https://huggingface.co/kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet#evaluation) |
| Ettin-400M ListNet | the public card has only train/validation loss | **no verifiable ranking metric** | Loss is not a substitute for MRR or Recall; not enough grounds to prioritise it. [card](https://huggingface.co/bansalaman18/reranker-msmarco-v1.1-ettin-encoder-400m-listnet#training-logs) |
| SimLM reranker | MS MARCO dev / TREC DL19 / DL20 | MRR@10 **0.438** / nDCG@10 **0.746 / 0.727** | The card's pipeline numbers. The paper's re-ranker setup uses top-200; other retriever candidates would change them. [card](https://huggingface.co/intfloat/simlm-msmarco-reranker), [paper](https://arxiv.org/html/2207.02578) |
| ELECTRA-base | MS MARCO dev / TREC DL19 | MRR@10 **0.3641** / nDCG@10 **0.7199** | Published speed **340 docs/s on V100**; not directly applicable to this project's lengths, batches or GPUs. [card](https://huggingface.co/cross-encoder/ms-marco-electra-base#performance) |
| monoT5-base | MS MARCO dev in the paper, reranking BM25 top-1000 | MRR@10 **0.381** | From the final EMNLP paper, differing from 0.363 in arXiv v1. Not a re-evaluation of the Hub revision. [final paper Table 1](https://aclanthology.org/2020.findings-emnlp.63.pdf) |

Small-scale NanoBEIR, full MS MARCO dev and TREC graded relevance are different evaluations. In particular, evaluations that force the gold into the candidates ignore first-stage retrieval failures. The metric this project needs is end-to-end Recall@10 on the actual candidates.

## 5. Representative models excluded or deferred

| Checkpoint | Decision | Reason |
|---|---|---|
| `cross-encoder/ettin-reranker-*-v1` | excluded | This family's fine-tuning data explicitly includes ~1.1M `amazon_qa` and 5M `amazon_reviews`. These are different checkpoints from the MS MARCO-only Ettin models above. Even where the source data name mentions pre-training, this model used it for reranker fine-tuning. [data card](https://huggingface.co/datasets/cross-encoder/ettin-reranker-v1-data#subsets), [training write-up](https://huggingface.co/blog/ettin-reranker) |
| `Qwen/Qwen3-Reranker-*` | excluded, eligibility cannot be shown | The technical report's supervised data list ends with `etc` and synthetic data, so the full fine-tuning sources cannot be verified. This does not mean Amazon data was confirmed. [Table 6](https://arxiv.org/html/2506.05176) |
| `Alibaba-NLP/gte-reranker-modernbert-base` | deferred | "Follows the existing GTE training recipe" does not establish this checkpoint's full fine-tuning data or auxiliary models. The ModernBERT name alone does not give it the same judgement as the candidates above. [Training Details](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base#training-details) |

## 6. Recommendations for the project

1. **Compare ModernBERT LambdaLoss and the SimLM reranker first.** The former has the length for a five-review bundle; the latter is small with strong published MS MARCO results. Their trade-offs differ.
2. Start ModernBERT at pair lengths 1,536/2,048. Earlier Qwen tokenizer diagnostics found 6.065%/1.890% of gold pairs exceeding 1,536/2,048, but those numbers cannot be reused for ModernBERT; re-measure with its tokenizer. earlier length report (`qwen_reranker_lengths_20261109.md`, removed in the cleanup)
3. For SimLM, account for both the 192-token training history and the 512-token structural cap. Treat per-review scoring with aggregation, or input shortening, as separate conditions. Scoring five reviews separately means 500 pairs per 100 candidates, so speed must be compared fairly against 100 bundled pairs.
4. Keep ModernBERT BCE as an initialisation control and Ettin-1B as a capacity comparison if compute allows. Ettin-400M has no published performance and gets lower priority. Run monoT5 as a separate experiment if only pure encoders are compared.
5. Compare on the same approved retriever/BM25 candidates, the same evaluation queries and labels, and the same top-k. Do not add gold candidates at evaluation time. Record Recall@10, MRR@10, candidate Recall@k, GPU time, peak VRAM and truncation rates together. Do not call a split already used for repeated selection an independent holdout.

## 7. Verification scope

- Configs, tokenizer maximum lengths, number of classification labels, Hub parameter counts and first weight commits were checked per model and saved in the evidence JSON.
- Dataset, metric and candidate conditions are kept separate in the performance table; models without published performance are marked as such.
- No project review text was read, printed or sent outside. No model weights were downloaded, run, trained or timed on project data.
- Existing code, configs, checkpoints and results were not changed; only this report and the public-metadata record were added.
