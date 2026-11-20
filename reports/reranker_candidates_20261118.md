# 데이터 규칙에 맞는 cross-encoder reranker 후보

조사일: 2026-11-18 KST. 공개 모델 카드, 논문, Hugging Face config/tokenizer 설정과 커밋 이력을 확인했다. 아래 성능은 저자 공개값이며 프로젝트 실측값이 아니다.

프로젝트 입력 구조를 기준으로 **ModernBERT-base LambdaLoss를 우선 실험하고, SimLM reranker를 짧은 입력 대조군으로 비교**하는 것을 권한다. Ettin MS MARCO 모델은 확장 후보지만, 크기나 공개 시기만으로 우위를 판단할 수 없다.

## 1. 적용한 데이터 규칙

[프로젝트 적격성 문서](../docs/PLM_학습데이터_적격성_검토.md)의 2026-11-13 교수님 답변 기록을 기준으로 했다.

- 전체 fine-tuning 데이터셋을 공개 자료에서 확인할 수 있어야 한다.
- 별도의 Amazon 리뷰·상품·검색 데이터셋으로 fine-tuning한 모델은 제외한다.
- 일반 pretraining에는 이 fine-tuning 제한을 적용하지 않는다. MS MARCO 등 일반 웹 데이터에 Amazon 페이지가 우연히 섞일 가능성만으로 금지하지 않는다.
- Hard-negative mining 모델과 distillation teacher에도 같은 기준을 적용한다.
- 아래의 '적합'은 공개 학습 이력에 따른 검토 판단이다. 이 reranker 체크포인트 각각에 대한 교수님의 개별 승인을 받았다는 뜻은 아니다. 기존 SimLM retriever의 승인과 reranker의 판정을 구분한다.

## 2. 모델 크기, 입력과 출력, 공개 시기

입력 길이는 **query + document + 특수 토큰을 합친 pair 전체**다. 두 텍스트에 각각 그 길이를 줄 수 있다는 의미가 아니다. M은 백만, B는 십억 파라미터다.

| 후보 | 파라미터 | 층 수 / hidden 크기 | pair 입력 길이 | 원시 출력 | 해당 가중치 최초 업로드(KST) |
|---|---:|---|---:|---|---|
| [ModernBERT-base LambdaLoss](https://huggingface.co/tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss) | 149.6M | 22 / 768 | 8,192 | `[B,1]` score | [2025-03-17](https://huggingface.co/tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss/commit/ae76f331d304ebf398288c9e941b7fcc9f68bca5) |
| [ModernBERT-base BCE](https://huggingface.co/tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce) | 149.6M | 22 / 768 | 8,192 | `[B,1]` score | [2025-02-12](https://huggingface.co/tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce/commit/e616b2bde37943cac99a759517d1526deb55a0e5) |
| [Ettin-400M ListNet](https://huggingface.co/bansalaman18/reranker-msmarco-v1.1-ettin-encoder-400m-listnet) | 395.8M | 28 / 1,024 | 7,999 | `[B,1]` score | [2026-01-01](https://huggingface.co/bansalaman18/reranker-msmarco-v1.1-ettin-encoder-400m-listnet/commit/880428f1afd2d916dcf237d75234b0b39f710243) |
| [Ettin-1B ListNet](https://huggingface.co/kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet) | 1.031B | 28 / 1,792 | 7,999 | `[B,1]` score | [2025-09-27](https://huggingface.co/kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet/commit/864f7b3d7e192dc70104e6fc1ec8835e0a9effc3) |
| [SimLM reranker](https://huggingface.co/intfloat/simlm-msmarco-reranker) | 약109M | 12 / 768 | 구조상 512, 학습 192 | `[B,1]` score | [2022-08-11](https://huggingface.co/intfloat/simlm-msmarco-reranker/commit/315af1b65e20cdf94ec1982fe01c8cd2ceab30a6) |
| [MS MARCO ELECTRA-base](https://huggingface.co/cross-encoder/ms-marco-electra-base) | 109.5M | 12 / 768 | 512 | `[B,1]` score | [2021-01-03](https://huggingface.co/cross-encoder/ms-marco-electra-base/commit/33dbf065fc93022d0842b82287cbaa6e25a438be) |
| [monoT5-base](https://huggingface.co/castorini/monot5-base-msmarco), encoder–decoder 대안 | 약220M | encoder 12 + decoder 12 / 768 | 학습·기본 tokenizer 512 | 1-step `[B,1,32128]` → 관련도 `[B]` | [2020-05-24](https://huggingface.co/castorini/monot5-base-msmarco/commit/49e544d0d6fc1a2afaafd96e99cdb5ec75f11ead) |

공개 시기는 공식 제품 출시일이 아니라 **확인 가능한 최초 가중치 커밋 날짜**다. 예전 저장소들의 API `createdAt`에는 2022-03-02가 일괄 기록된 경우가 있어 그 값을 출시일로 사용하지 않았다. 파일 업로드 이전에 다른 경로로 배포되었을 가능성은 있다.

숫자는 [저장한 공개 메타데이터/config](reranker_candidates_20261118_sources.json)로 추적할 수 있다. SimLM 크기는 ELECTRA-base 규모로 반올림했고, monoT5는 논문의 통상적인 220M 표기를 썼다. 나머지는 Hub 파라미터 집계다.

일반 encoder 후보의 tensor 흐름은 다음과 같다.

`input_ids [B,L] → hidden states [B,L,H] → 분류 head logits [B,1] → 최종 scores [B]`

여기서 hidden 크기 768/1,024/1,792는 모델 내부 차원이다. Reranker가 반환하는 것은 각 pair의 관련도 점수 하나다. 모델·라이브러리 설정에 따라 logits에 sigmoid를 적용할 수 있다. 확인한 ModernBERT LambdaLoss와 Ettin config에는 Sentence Transformers용 sigmoid 설정이 저장되어 있으므로 raw logits와 `predict()` 출력을 혼동하지 않는다. 이 값이 프로젝트 정답 확률로 보정되어 있다는 근거는 없다.

monoT5는 순수 encoder-only cross-encoder가 아니다. Query/document를 함께 입력하고 첫 decoder step의 `true`/`false` 두 logit만 softmax하여 점수를 얻는다. T5의 512는 이 학습 설정과 기본 입력 제한이며 BERT식 절대 위치 임베딩의 구조적 상한과는 다르다. [monoT5 논문](https://aclanthology.org/2020.findings-emnlp.63.pdf)

## 3. 데이터 적격성 근거와 특징

| 후보 | 확인한 fine-tuning 이력 | 판정·특징 |
|---|---|---|
| ModernBERT LambdaLoss | ModernBERT-base MLM backbone → `sentence-transformers/msmarco`의 query/doc_ids/labels 목록 399,282개, LambdaLoss | 적합. 원본 MS MARCO triplets를 묶은 labeled-list 계열이며 teacher score 데이터와 구별된다. 순위 손실, 긴 입력, 비교적 작은 모델을 함께 확보한다. [모델 카드](https://huggingface.co/tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss), [데이터 구성](https://huggingface.co/datasets/sentence-transformers/msmarco#dataset-subsets) |
| ModernBERT BCE | ModernBERT-base → `microsoft/ms_marco` v1.1의 82,326 pairs, binary cross-entropy | 적합. 학습량이 작은 warm start/대조군. LambdaLoss 모델과 데이터·학습 설정도 달라 두 체크포인트 비교를 loss만의 ablation으로 해석하면 안 된다. [모델 카드](https://huggingface.co/tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce) |
| Ettin 400M/1B ListNet | 각각 Ettin MLM backbone → `microsoft/ms_marco` v1.1의 78,704 query lists, ListNet | 적합. 공개 카드상 별도 증류 teacher가 없는 label 기반 학습. 400M은 5 epochs, 1B는 1 epoch. 파생 체크포인트의 license는 미기재이며 backbone MIT와 구분한다. [400M 카드](https://huggingface.co/bansalaman18/reranker-msmarco-v1.1-ettin-encoder-400m-listnet), [1B 카드](https://huggingface.co/kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet) |
| SimLM reranker | ELECTRA-base → MS MARCO listwise 학습. BM25 및 자체 MS MARCO retriever 학습으로 이어지는 mining 경로를 논문에 명시 | 적합. 이름과 달리 reranker backbone은 SimLM retriever가 아닌 ELECTRA-base다. 강한 MS MARCO 공개 성능. 학습 pair 길이가 192라 긴 리뷰 묶음에는 길이 적응 검증이 필요하다. MIT. [논문 3.2절·Table 13](https://arxiv.org/html/2207.02578) |
| ELECTRA-base | 범용 ELECTRA-base discriminator → MS MARCO passage ranking | 적합. 단순한 512-token baseline, Apache-2.0. 공개 V100 속도 자료가 있다. [모델 카드](https://huggingface.co/cross-encoder/ms-marco-electra-base) |
| monoT5-base | 범용 T5-base → MS MARCO passage 100k steps | 적합 후보. 공식 모델 카드와 논문이 일치하는 경로다. Encoder–decoder 방식을 비교할 때 유용하다. 도메인 전이용으로 저자는 별도 10k checkpoint를 권장하므로 아래 100k 결과를 10k 모델에 옮겨 적지 않는다. [모델 카드](https://huggingface.co/castorini/monot5-base-msmarco) |

ModernBERT의 긴 입력 효율은 local/global attention, RoPE, unpadding 등의 구조와 관련된다. 다만 가능한 최대 길이가 8K라는 사실만으로 이 reranker가 긴 리뷰 묶음에 잘 학습되어 있다고 볼 수 없다. [기반 모델 카드](https://huggingface.co/answerdotai/ModernBERT-base)

## 4. 공개 성능

모두 저자 공개값이다. 0~1 척도로 표기했다. 별도 표기된 실험끼리 숫자만 비교해 전체 순위를 매기지 않는다.

| 모델 | 평가 조건 | 공개 수치 | 해석 |
|---|---|---|---|
| ModernBERT LambdaLoss | NanoBEIR 3종(MS MARCO/NFCorpus/NQ), R100 | 평균 nDCG@10 **0.6329**, NanoMSMARCO MRR@10 **0.6690** | 정답 강제 포함(`always_rerank_positives=true`). 전체 MS MARCO dev MRR가 아니다. [카드](https://huggingface.co/tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss#evaluation) |
| ModernBERT BCE | 카드의 NanoBEIR_mean, 구형 evaluator | 평균 nDCG@10 **0.5048** | 평가 설정을 완전히 맞춘 비교가 아니므로 LambdaLoss 효과량으로 해석 불가. [카드](https://huggingface.co/tomaarsen/reranker-msmarco-v1.1-ModernBERT-base-bce#evaluation) |
| Ettin-1B ListNet | NanoBEIR 같은 3종, R100 | 평균 nDCG@10 **0.5804**, NanoMSMARCO MRR@10 **0.5889** | 정답 강제 포함. 공개값만으로 1B가 작은 ModernBERT보다 좋다고 볼 근거가 없다. [카드](https://huggingface.co/kdhole/reranker-msmarco-v1.1-ettin-encoder-1b-listnet#evaluation) |
| Ettin-400M ListNet | 공개 카드에는 train/validation loss만 있음 | **확인 가능한 ranking 지표 없음** | Loss를 MRR·Recall로 대체하지 않는다. 성능 우선 후보로 권할 근거 부족. [카드](https://huggingface.co/bansalaman18/reranker-msmarco-v1.1-ettin-encoder-400m-listnet#training-logs) |
| SimLM reranker | MS MARCO dev / TREC DL19 / DL20 | MRR@10 **0.438** / nDCG@10 **0.746 / 0.727** | 카드의 평가 pipeline 수치. 논문 re-ranker 설정은 top-200; 다른 retriever 후보에 적용하면 달라진다. [카드](https://huggingface.co/intfloat/simlm-msmarco-reranker), [논문](https://arxiv.org/html/2207.02578) |
| ELECTRA-base | MS MARCO dev / TREC DL19 | MRR@10 **0.3641** / nDCG@10 **0.7199** | 공개 속도 **340 docs/s, V100**. 프로젝트의 길이·batch·GPU에 그대로 적용하지 않는다. [카드](https://huggingface.co/cross-encoder/ms-marco-electra-base#performance) |
| monoT5-base | 논문 MS MARCO dev, BM25 top-1000 재정렬 | MRR@10 **0.381** | EMNLP 최종 논문의 수치. 초기 arXiv v1의 0.363과 다르다. 해당 Hub revision을 이번에 재평가한 수치는 아니다. [최종 논문 Table 1](https://aclanthology.org/2020.findings-emnlp.63.pdf) |

NanoBEIR의 소규모 평가, MS MARCO 전체 dev, TREC의 graded relevance는 서로 다른 평가다. 특히 정답을 후보에 강제로 넣는 평가는 첫 단계 검색 실패를 반영하지 않는다. 프로젝트에서 필요한 지표는 실제 후보를 그대로 사용한 end-to-end Recall@10이다.

## 5. 제외하거나 보류한 대표 모델

| 체크포인트 | 판단 | 근거 |
|---|---|---|
| `cross-encoder/ettin-reranker-*-v1` | 제외 | 이 계열의 fine-tuning 데이터에 `amazon_qa` 약 1.1M, `amazon_reviews` 5M이 명시되어 있다. 위의 MS MARCO-only Ettin 모델과 다른 체크포인트다. 원천 데이터 이름에 pre-training이 있어도 이 모델에서는 reranker fine-tuning에 사용했다. [데이터 카드](https://huggingface.co/datasets/cross-encoder/ettin-reranker-v1-data#subsets), [학습 설명](https://huggingface.co/blog/ettin-reranker) |
| `Qwen/Qwen3-Reranker-*` | 적격성 입증 불가로 제외 | 기술 보고서의 supervised 데이터 목록은 `etc`와 합성 데이터로 남아 있어 전체 fine-tuning 출처를 입증하지 못한다. Amazon 사용이 확인됐다는 의미는 아니다. [Table 6](https://arxiv.org/html/2506.05176) |
| `Alibaba-NLP/gte-reranker-modernbert-base` | 보류 | 기존 GTE 학습 방식을 따른다는 설명만으로 해당 체크포인트의 전체 fine-tuning 데이터와 보조 모델 이력을 확정할 수 없다. ModernBERT라는 이름만으로 위 후보와 동일 판정할 수 없다. [Training Details](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base#training-details) |

## 6. 프로젝트에 대한 추천

1. **우선 비교: ModernBERT LambdaLoss와 SimLM reranker.** 전자는 리뷰 5개 묶음을 처리할 길이가 있고, 후자는 작은 모델로 강한 MS MARCO 성능이 공개되어 있다. 서로 다른 장단점을 비교할 수 있다.
2. ModernBERT는 pair 길이 1,536/2,048을 시작점으로 비교한다. 기존 Qwen tokenizer 진단에서 1,536/2,048 초과율은 정답 pair 기준 6.065%/1.890%였지만, 이 수치는 ModernBERT에 재사용할 수 없다. 해당 tokenizer로 다시 측정한다. [기존 길이 보고서](qwen_reranker_lengths_20261109.md)
3. SimLM은 192-token 학습 이력과 512-token 구조 상한을 모두 고려한다. 리뷰별 채점 후 집계나 입력 축약을 별도 조건으로 둔다. 리뷰 5개를 각각 채점하면 후보 100개당 500 pairs가 되어, 묶음 입력 100 pairs와 속도를 공정하게 비교해야 한다.
4. ModernBERT BCE는 초기화 대조군으로, Ettin-1B는 계산 여유가 있을 때 용량 비교군으로 둔다. Ettin-400M은 공개 성능이 없어 우선순위를 낮춘다. 순수 encoder만 비교하려면 monoT5는 별도 실험으로 둔다.
5. 동일한 승인된 retriever/BM25 후보, 동일한 평가 query와 정답, 동일한 top-k에서 비교한다. 정답 후보를 평가 때 추가하지 않는다. Recall@10, MRR@10, 후보 Recall@k, GPU 시간, peak VRAM, truncation 비율을 함께 기록한다. 이미 여러 번 선택에 사용한 split을 독립 holdout이라고 부르지 않는다.

## 7. 검증 범위

- 모델별 config, tokenizer 최대 길이, 분류 label 수, Hub 파라미터 집계, 최초 가중치 커밋을 확인하고 근거 JSON에 저장했다.
- 성능표의 데이터셋·metric·후보 조건을 구분했다. 성능 미공개 모델은 미공개로 남겼다.
- 프로젝트 리뷰 원문을 읽거나 출력·외부 전송하지 않았다. 모델 가중치 다운로드, forward, 학습, 프로젝트 성능/속도 측정은 수행하지 않았다.
- 기존 코드·config·checkpoint·결과는 변경하지 않았다. 새 보고서와 공개 메타데이터 기록만 추가했다.
