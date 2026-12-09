# 사전학습 모델 학습 데이터 적격성 검토

> 개발 당시 기록이다. 본문의 명령과 `src/`·`scripts/` 경로는 정리 전 구조(commit `5d73d4f`) 기준이며, 현재 실행 방법은 [최종 제출 재현 안내](R2_FULL_재현.md)를 따른다.

갱신: 2026-11-13 KST. **교수님이 SimLM, CoT-MAE, Contriever의 아래 세 MS MARCO 체크포인트를 사용 가능하다고 확인했다.** 다른 체크포인트는 공개 자료에 따른 팀 검토다. 세 승인 모델의 프로젝트 내 성능은 아직 측정하지 않았다.

## 0. 판정 기준 (2026-11-13 교수님 답변 반영)

| 경우 | 판정 |
|---|---|
| 공개 자료에서 사용한 전체 fine-tuning 데이터셋을 확인할 수 있고 별도의 Amazon 리뷰·상품·검색 데이터셋을 쓰지 않음 | 허용 |
| MS MARCO 등 일반 웹 데이터에 Amazon 페이지가 우연히 포함될 가능성 | 그 가능성만으로 사용을 금지하지 않음 |
| fine-tuning에 별도의 Amazon 리뷰·상품·검색 데이터셋 사용 | 불허 |
| fine-tuning 데이터셋 전체를 공개 자료에서 확인할 수 없음 | 적격성 입증 보류 |
| pretraining 데이터 | 위 fine-tuning 데이터 제한 미적용 |

Hard negative 선정 모델과 distillation teacher에도 동일한 기준을 적용한다. 최종 보고서에 사용한 체크포인트와 학습 이력 근거를 명시한다.

## 1. 현재 사용 중인 모델

| Checkpoint | 판정 | 근거 |
|---|---|---|
| `intfloat/e5-large-v2`, `intfloat/e5-base-v2` | **보류 (v2 fine-tuning 이력 미확인)** | [large-v2](https://huggingface.co/intfloat/e5-large-v2#training-details)와 [base-v2](https://huggingface.co/intfloat/e5-base-v2#training-details) 카드가 가리키는 [E5 논문](https://arxiv.org/html/2212.03533#S5.SS1)은 v1 학습 근거다. [저자 답변](https://huggingface.co/intfloat/e5-base-v2/discussions/1)은 v2의 사전학습 데이터 규모와 다양성이 커졌다고 설명한다. v2의 전체 fine-tuning 데이터셋 및 보조 모델 이력은 이 자료에서 확인되지 않는다. |
| `Qwen/Qwen3-Reranker-0.6B` | **불허 (검증 불가)** | [Model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)에 학습 데이터 항목이 없다. [기술 보고서](https://arxiv.org/abs/2506.05176) Table 6의 labeled data 목록은 ".etc"로 끝난다. 합성 데이터는 비공개인 Qwen3 사전학습 corpus에서 만들었다. Reranker만 쓴 데이터는 따로 밝히지 않았다. |
| `BAAI/bge-reranker-v2-m3` (pilot), `BAAI/bge-base-en-v1.5` | **보류 (체크포인트별 fine-tuning 이력 확인 필요)** | [BGE-M3 논문](https://arxiv.org/abs/2402.03216) Table 1과 [C-Pack](https://arxiv.org/abs/2309.07597)은 BGE-M3 학습 이력을 검토할 때 참고할 수 있다. 각 체크포인트의 fine-tuning 단계와 보조 모델은 따로 확인한다. |
| `FacebookAI/roberta-base`, `microsoft/deberta-v3-base/large` (category SSL) | 허용으로 보임 | 범용 사전학습(MLM 또는 RTD)만 거친 checkpoint다. 공지 1번이 RoBERTa를 직접 언급했다. 최종 보고서에는 각 card를 인용한다. |

## 2. 이전 검토 후보

아래 표는 답변 이전 조사 내용이다. Contrastive pretraining에 Amazon 데이터가 등장한다는 근거만 있는 행은 최종 판정을 보류한다. 후보로 다시 검토할 때는 fine-tuning 데이터와 보조 모델을 확인한다.

| Checkpoint | 길이 | 판정 | 근거 |
|---|---:|---|---|
| `nomic-ai/nomic-embed-text-v1.5` | 8192 | Amazon 포함 | [논문](https://arxiv.org/abs/2402.01613) Table 7의 contrastive 데이터에 Amazon Reviews와 AmazonQA |
| `Alibaba-NLP/gte-large-en-v1.5` (GTE 계열) | 8192 | Amazon 포함 | [GTE 논문](https://arxiv.org/abs/2308.03281) Appendix A.1에 Amazon QA와 Amazon reviews |
| `intfloat/multilingual-e5-*` | 512 | Amazon 포함 | [mE5](https://arxiv.org/abs/2402.05672) Appendix A의 "Misc. SBERT Data"에 AmazonQA, AmazonReview |
| `sentence-transformers/all-mpnet-base-v2` (all-* 계열) | 384 | Amazon 포함 | [data_config.json](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/raw/main/data_config.json)에 `amazon-qa-train-pairs.jsonl.gz` |
| `sentence-transformers/multi-qa-*` | 512 | Amazon 포함 | [Card](https://huggingface.co/sentence-transformers/multi-qa-mpnet-base-dot-v1) 학습표에 Amazon-QA 2,448,839 pairs |
| `jinaai/jina-embeddings-v2-base-en` | 8192 | 검증 불가 | [논문](https://arxiv.org/abs/2310.19923) 5.1절: "roughly 40 diverse data sources", 이름 없음 |
| `ibm-granite/granite-embedding-english-r2`와 reranker | 8192 | 검증 불가 | [논문](https://arxiv.org/abs/2508.21085) 3.1절에 IBM-internal paired data |
| `Snowflake/snowflake-arctic-embed-*` | 512 | 검증 불가 | [보고서](https://arxiv.org/abs/2405.05374) 3.4절의 web search 데이터 출처 미기재, 초기화도 E5 |
| `Alibaba-NLP/gte-modernbert-base`, `gte-reranker-modernbert-base`, `gte-multilingual-reranker-base` | 8192 | 검증 불가 | Card에 데이터 목록 없음, GTE 학습 방식을 따른다고만 기재 |
| `facebook/dragon-plus-*` | 512 | 검증 불가 | [논문](https://arxiv.org/abs/2302.07452) 3.4절의 teacher에 GTR-XXL. [GTR](https://arxiv.org/abs/2112.07899)은 이름 없는 2B community QA pair로 사전학습 |
| `naver/trecdl22-crossencoder-*` | - | 검증 불가 | README가 비어 있음 |
| `xpmir/cross-encoder-ettin-*-DistillRankNET` | - | 검증 불가 | Distillation teacher 미기재 |

공개 long-context embedding 모델은 대부분 Amazon 데이터를 썼거나 데이터를 확인할 수 없었다.
**8K 입력이 되면서 규칙을 확실히 만족하려면 MLM-only backbone(ModernBERT, Ettin)에서 MS MARCO와 프로젝트 데이터로 직접 학습하는 경로가 가장 안전하다.**

## 3. 추천 bi-encoder

| 순위 | Checkpoint | 최대 길이 | 학습 이력 (문서 근거) | 주의 |
|---|---|---:|---|---|
| 추가 확인 (long) | [`joe32140/ModernBERT-large-msmarco`](https://huggingface.co/joe32140/ModernBERT-large-msmarco) | 8192 | Base `answerdotai/ModernBERT-large`(MLM only). 데이터 `sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1`(MS MARCO triplet 11.66M), CachedMultipleNegativesRankingLoss | Negative 선정 모델 확인 필요(5절). Card 본문에 license 미기재, 소개문은 "base"라고 적어 base model 표기와 다르다. Card의 BEIR NDCG@10은 FiQA 34.35, SciFact 63.66, TREC-COVID 77.49다. |
| 1' (long, 직접 학습) | [`answerdotai/ModernBERT-large`](https://huggingface.co/answerdotai/ModernBERT-large) 또는 [`jhu-clsp/ettin-encoder-400m`/`1b`](https://huggingface.co/jhu-clsp/ettin-encoder-1b) | 8192 / 8K | MLM-only. [ModernBERT 논문](https://arxiv.org/abs/2412.13663) 2.2절. Ettin은 학습 데이터를 공개했고 MIT license다 ([논문](https://arxiv.org/abs/2507.11412)). | 위와 같은 MS MARCO 데이터로 1차 학습한 뒤 프로젝트 데이터로 학습한다. 학습 비용이 들지만 이력을 우리가 전부 기록할 수 있다. |
| 2 (512) | [`facebook/contriever-msmarco`](https://huggingface.co/facebook/contriever-msmarco) | 512 | Wikipedia·CCNet 비지도 contrastive pretraining 후 MS MARCO fine-tuning. 첫 MS MARCO 모델이 hard negative를 채굴했다. [Contriever 논문, 4절과 Appendix A.2](https://arxiv.org/html/2112.09118) | **교수님 허용 확인.** |
| 3 (MaxSim) | [`colbert-ir/colbertv2.0`](https://huggingface.co/colbert-ir/colbertv2.0) | 512 | MS MARCO passage. Teacher `cross-encoder/ms-marco-MiniLM-L6-v2`(MS MARCO) ([논문](https://arxiv.org/abs/2112.01488) 3.2절) | MIT. Late interaction이라 별도 index가 필요하다. |

현재 per-review 인코딩에서 512 tokens를 넘는 리뷰는 1.2~1.6%다. 상품은 11.3%가 잘리며 대부분 description이다 ([길이 진단](../reports/dense_lengths_20261104.md)).
Bi-encoder에서 8K의 이득은 주로 상품 쪽이다.

### 3.1 SimLM, CoT-MAE 검토 (2026-11-13 추가)

둘 다 BERT-base에서 시작해 **MS MARCO corpus로 자기지도 사전학습을 하고 MS MARCO로 fine-tuning했다**. Amazon 데이터는 어느 문서에도 없다.
Model card만으로는 근거가 부족하므로 논문과 GitHub README를 함께 인용한다.

| Checkpoint | 학습 이력 (문서 근거) | Teacher | MS MARCO dev MRR@10 | License |
|---|---|---|---:|---|
| [`intfloat/simlm-base-msmarco-finetuned`](https://huggingface.co/intfloat/simlm-base-msmarco-finetuned) | BERT-base 초기화 후 MS MARCO passage에 replaced LM 사전학습. BM25 negative, mined negative, distillation 순으로 fine-tuning ([논문](https://arxiv.org/abs/2207.02578) 3.1, 3.2, 4.1절; [GitHub](https://github.com/microsoft/unilm/tree/master/simlm)) | SimLM re-ranker: ELECTRA-base 초기화, MS MARCO listwise 학습 | 41.1 | MIT |
| [`intfloat/simlm-base-msmarco`](https://huggingface.co/intfloat/simlm-base-msmarco) | 위의 사전학습 단계만. README는 비어 있어 GitHub 표("pre-trained on MS-MARCO passage corpus")를 인용한다. | 없음 | - | MIT |
| [`caskcsg/cotmae_base_msmarco_retriever`](https://huggingface.co/caskcsg/cotmae_base_msmarco_retriever) | bert-base-uncased에서 MS MARCO 문서로 MLM과 context MLM 사전학습. BM25 negative 후 자체 mined negative로 2단계 fine-tuning ([논문](https://arxiv.org/abs/2208.07670); [GitHub](https://github.com/caskcsg/ir/tree/main/cotmae)) | 없음 (논문: "we do NOT use any enhanced methods") | 39.4 | 가중치 미기재 (코드는 Apache-2.0) |
| [`caskcsg/cotmae_base_uncased`](https://huggingface.co/caskcsg/cotmae_base_uncased) | 위의 사전학습 단계만 ("trained with unsupervised MS-Marco corpus") | 없음 | - | 미기재 |

판정은 **두 MS MARCO retriever 모두 교수님 허용 확인**이다. 프로젝트에서 비교할 때는 다음 차이를 고려한다.

1. **학습 길이가 짧다.** SimLM card 예제는 query 32, passage 144 tokens를 쓰고, CoT-MAE 사전학습 span은 128 tokens다.
   우리 상품 입력은 중앙값 280, p95 635 tokens다(같은 BERT uncased 계열 tokenizer 기준). 144로 자르면 상품 대부분이 잘린다.
   512로 늘리면 retrieval 학습 때 보지 못한 길이가 되므로, 우리 데이터로 512 fine-tuning을 해야 한다. 최대치도 E5와 같은 512다.
2. **사전학습 corpus가 MS MARCO뿐이다.** 리뷰→상품 도메인으로의 zero-shot 전이가 약할 수 있다.
   [Query-as-context 논문](https://arxiv.org/abs/2212.09598) Table 2의 CoT-MAE BEIR 평균은 0.417이다(같은 저자 계열의 재현값).
3. **BERT-base(110M)다.** E5-large(335M)보다 용량이 작다. 대신 빠르므로 negative 수나 입력 길이에 예산을 더 쓸 수 있다.

`facebook/contriever-msmarco`는 도메인 전이 대조군으로 쓸 수 있다. `intfloat/simlm-base-msmarco`와 `caskcsg/cotmae_base_uncased`는 사전학습 가중치에서 직접 학습하는 비교군 후보로 남긴다.

## 4. 추천 cross-encoder

| 순위 | Checkpoint | 최대 길이 | 학습 이력 (문서 근거) | 주의 |
|---|---|---:|---|---|
| 1 (long, 직접 학습) | `answerdotai/ModernBERT-large` 또는 `jhu-clsp/ettin-encoder-400m`/`1b` | 8K | MLM-only backbone | 기존 설계의 1,536-token pair를 그대로 쓸 수 있다. 설계 문서의 loss와 split을 그대로 적용한다. |
| 1의 warm start | [`tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce`](https://huggingface.co/tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce) | 8192 | ModernBERT-base + `microsoft/ms_marco` v1.1 82k pair, BCE. apache-2.0 | 학습량이 작은 예제 모델이다. NanoBEIR 평균 NDCG@10 0.5048 |
| 1의 warm start | [`kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet`](https://huggingface.co/kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet) | 7999 | Ettin-1b + `microsoft/ms_marco` v1.1 78.7k, ListNet | License 미기재. NanoBEIR R100 평균 NDCG@10 0.5804 |
| 2 (512) | [`castorini/monot5-base-msmarco`](https://huggingface.co/castorini/monot5-base-msmarco) | 512 | T5-base: C4, Wiki-DPR와 GLUE/SuperGLUE 혼합 사전학습([t5-base card](https://huggingface.co/google-t5/t5-base)). 이후 MS MARCO passage 100k steps | 학습 입력은 512 tokens([논문](https://arxiv.org/abs/2003.06713) 3.2절). `monot5-3b-msmarco-10k`는 card가 distillation 논문을 링크하므로 따로 확인한다. |
| 2' (512) | [`intfloat/simlm-msmarco-reranker`](https://huggingface.co/intfloat/simlm-msmarco-reranker) | 192 (card 예제) | ELECTRA-base 초기화, MS MARCO에서 SimLM retriever가 고른 negative로 listwise 학습 (SimLM 논문 3.2절, Fig. 2) | MIT. Card의 dev MRR@10 43.8. `caskcsg/cotmae_base_msmarco_reranker`(card 43.9)는 초기화 checkpoint가 미기재라 문의가 필요하다. |
| 3 (512, 빠름) | [`cross-encoder/ms-marco-electra-base`](https://huggingface.co/cross-encoder/ms-marco-electra-base) | 512 | Base `google/electra-base-discriminator`, MS MARCO passage. apache-2.0 | `ms-marco-MiniLM-L12-v2`도 MS MARCO만 썼다. 다만 base인 MiniLM card는 "in-house UniLM v2"에서 distill했다고만 적어 문서 근거가 더 약하다. |

## 5. 추가 검토할 체크포인트

1. **`intfloat/e5-large` (v1)**. E5 논문 5.1절은 MS MARCO, Natural Questions, SimCSE의 NLI를 fine-tuning에 사용했고, MS MARCO와 NQ에서 SimLM이 채굴한 hard negative와 reranker 점수를 재사용했다고 명시한다. SimLM 논문에서 두 데이터셋의 학습 절차를 추적할 수 있다. 팀 판단으로는 v2보다 적격성 근거가 명확한 후보다. [E5 논문 5.1절](https://arxiv.org/html/2212.03533#S5.SS1), [SimLM 논문 3.2절 및 4.1절](https://arxiv.org/html/2207.02578)
2. **`intfloat/e5-large-unsupervised`**. 공식 카드에 supervised fine-tuning 전 가중치라고 명시돼 있다. 교수님의 pretraining 예외에 비춰 직접 fine-tuning할 후보로 검토할 수 있다. 현재 E5 코드와 같은 prefix와 mean pooling을 사용한다. [E5-large-unsupervised 모델 카드](https://huggingface.co/intfloat/e5-large-unsupervised)
3. **`joe32140/ModernBERT-large-msmarco`**. MS MARCO triplet을 만든 negative 선정 모델들도 같은 기준으로 확인해야 한다. [MS MARCO triplet 데이터 카드](https://huggingface.co/datasets/sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1)

## 6. 프로젝트 영향

- E5 v2 전용 노트북, 주요 E5 v2 벡터·가중치·LTR 캐시, Qwen reranker 실행 경로를 정리했다. 과거 제출 CSV, 지표, 실행 설정과 입력 출처 기록은 보존했다.
- BGE embedding preset은 별도로 적격성 확인이 필요하다.
- 현재 최고 제출(LoRA E5 + BM25 fusion)은 E5-v2 기반이다. 승인 모델로 전환할 경우 해당 모델에서 LoRA를 다시 학습하고 임베딩·후보·fusion 점수를 재생성한다. 기존 stage-two hard-negative pool의 same-path/global-dense 후보는 E5-v2 LoRA 임베딩으로 채굴했으므로, 새 모델의 학습에 쓰려면 승인된 retriever로 다시 채굴한다. BM25는 독립 대조군으로 사용할 수 있다. [Stage-two pool 생성 기록](../reports/hard_negative_stage2_20261110.md)
- 기존 `preprocessing.json`은 E5-base-v2 토크나이저로 [UNK] 표기를 정규화한다. 새 Contriever 학습은 기존 세 JSON과 해시가 일치하는 [Contriever 전처리 결과](../reports/preprocessing_contriever_20261114.md)를 읽는다.
- BM25 계열과 RoBERTa/DeBERTa category 모델은 영향이 없다.

## 7. 다음 단계 제안

1. 같은 inner 1,600 split에서 승인된 SimLM, CoT-MAE, Contriever와 BM25를 비교한다. 지표는 Recall@10과 후보 Recall@200이다.
   SimLM과 CoT-MAE는 상품 입력 144 tokens와 512 tokens를 둘 다 측정한다.
2. 가장 나은 bi-encoder를 기존 LoRA 학습 경로로 fine-tuning한다. 모델별 prefix와 pooling은 새 encoder config에 명시한다.
3. Reranker는 monoT5-base(512)와 ModernBERT/Ettin cross-encoder(1,536)를 같은 후보 200개에서 비교한다.
