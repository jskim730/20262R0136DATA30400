# Cross-encoder reranker 설계안

> Qwen을 사용했던 초기 설계 기록이다. Qwen 실행 경로는 종료했으며 다음 cross-encoder는 [모델 적격성 검토](PLM_학습데이터_적격성_검토.md)를 따른다.

작성: 2026-11-07 KST. 상태: **설계 제안이며 reranker 구현·학습·속도 측정은 아직 수행하지 않았다.** 아래 숫자는 기존 검증 결과와 새 실험의 시작값을 구분한다. 기존 retrieval/training config는 변경하지 않는다.

## 1. 권장 첫 실험

| 항목 | 시작값 | 비교 또는 확인할 항목 |
|---|---|---|
| Backbone | `Qwen/Qwen3-Reranker-0.6B` | encoder 대조군 `BAAI/bge-reranker-v2-m3`; 비용 우선 대안 `Alibaba-NLP/gte-multilingual-reranker-base` |
| 학습 방식 | 기존 reranker checkpoint에 LoRA | 4B 모델은 작은 모델의 입력·평가 경로를 검증한 뒤 비교 |
| Query | 같은 상품을 설명하는 리뷰 5개를 구분자로 연결 | 리뷰별 독립 채점 후 Top-3/mean 집계는 별도 실험 |
| Document | 상품 하나의 title, store, features, description | 빈 필드는 생략; ID와 gold category는 텍스트에 넣지 않음 |
| 입력 길이 | pair 전체 최대 1,536 tokens | 1,024/2,048 비교; 실제 모델 tokenizer로 손실률 재측정 |
| 추론 후보 | 현재 LoRA E5 Top-3 상위 200개 | 100/300 및 BM25 보충 후보를 inner에서 비교 |
| 학습 목록 | query마다 정답 1개 + distinct negatives 15개 | 1+7과 비교 |
| Negative 시작 구성 | current LoRA 10 + BM25 4 + random 1 | 현재 retriever에서 mining; 같은 category도 오답이면 negative |
| Ranking loss | sampled-list softmax CE, temperature 1.0 | 동일 negative에서 balanced BCE 대조군 |
| Category loss | 기본값 off | query-only 계층형 category CE, weight 0.03/0.1 비교 |
| Split | 기존 train 14,400 / inner 1,600 / outer 4,000 | 기존 query index/ID와 hash를 그대로 고정 |
| 학습량 | 최대 2 epochs, epoch 0/1/2 비교 | best는 end-to-end inner Recall@10으로 선택 |
| Batch 시작값 | microbatch 1 query, effective 32 queries | VRAM 측정 후 microbatch만 조정 |
| 재현성 | seed 42, 개별 run, model revision/hash 고정 | source, split, candidates, tokenizer, serializer identity 기록 |

이는 최적값을 확정한 표가 아니다. 한 번에 여러 요소를 바꾸지 않고 baseline과 각 변경의 효과를 분리하기 위한 시작안이다. 저장된 AWS 안내의 L4 24GB를 계획상 가정하며 현재 AWS GPU 접속 상태를 확인한 것은 아니다.

## 2. 확인한 프로젝트 조건

2026-11-07 로컬 검증에서 `data/source_manifest.json`의 원본 7개 모두 size/SHA-256이 일치했다. `load_source`로 canonical processed 데이터의 hash, 원본 연결, schema 보존도 확인했다.

- Catalog: 50,000개. 필드는 `item_id`, `title`, `store`, `features`, `description`이며 **category 필드는 없다**.
- Train: 20,000 queries, 모두 서로 다른 정답 상품. query당 리뷰 5개, 정답 `item_id`, `category_path`가 있다.
- Test: 19,858 queries, query ID와 리뷰만 있고 category path는 없다.
- 현재 E5 학습 run: `lora_e5_large_category_warm_full_05`, epoch 3. 학습은 Top-2, 후속 retrieval은 Top-3이다.
- E5는 기존 split의 train만 학습했다. reranker를 다른 split으로 임의 재분할하면 encoder가 이미 학습한 query가 reranker 평가셋에 들어갈 수 있다.

기존 [aggregation 결과](../runs/lora_aggregation_ablation_20261106/aggregation_metrics.json)의 LoRA Top-3:

| 지표 | Inner 1,600 | Outer 4,000 |
|---|---:|---:|
| Recall@10 | 60.9375% | 60.7500% |
| Candidate Recall@100 | 89.5625% | 89.5500% |
| Candidate Recall@200 | 94.5625% | 94.5500% |
| Candidate Recall@300 | 96.4375% | 96.3750% |
| Candidate Recall@500 | 98.2500% | 98.1750% |

이 outer는 과거 설계 탐색에 사용되어 완전히 독립적인 최종 holdout이 아니다. 예전 frozen E5의 후보 recall과 현재 LoRA 결과를 섞지 않는다.

현재 강한 비교 기준에는 LoRA+BM25 minmax 80:20도 있다. [현재 제출 기록](../reports/submissions_processed_kaggle_20261106.json)에 사용자 보고 Kaggle Recall@10 0.66602가 저장되어 있으며 온라인 검증은 하지 않았다. [개발 결과](../runs/lora_bm25_fusion_full_20261106/summary.json)의 이 설정은 전체 20,000개를 보고 선택되어 outer 65.65%도 사후 비교다. inner에서만 고른 fusion 설정은 BM25 weight 0.25다. 새 reranker는 dense 단독뿐 아니라 이 hybrid 계열과도 비교한다.

## 3. 모델이 받는 입력과 tensor 흐름

하나의 query는 리뷰 5개를 묶은 것이다. 5개를 서로 다른 정답 query처럼 취급하지 않는다. 한 번의 pair 채점은 query 하나와 후보 상품 하나를 결합한다. 학습용 후보 16개는 하나의 거대한 prompt에 넣지 않고 **16개 pair의 점수를 비교**한다.

```text
Query:
Review 1: <processed review 1>
...
Review 5: <processed review 5>

Document:
title: <title>
store: <store, when present>
features: <features, when present>
description: <description, when present>
```

위는 schema placeholder이고 실제 리뷰 예시는 문서/로그에 넣지 않는다. 리뷰 점수·도움됨 수 등 추가 필드는 첫 실험에 포함하지 않는다. `store`를 확정적인 brand로 바꾸지 않는다.

Qwen은 공식 chat template, answer suffix, yes/no token을 유지하고 task instruction만 다음 의미로 고정한다: “Given five reviews of one product, determine whether the candidate product is the exact product being reviewed. Use specific product details, not only broad category similarity.” 이것은 과제용 instruction 제안이며 성능 개선이 확인된 문구가 아니다.

```text
B queries × G=16 candidates
  → tokenizer input_ids, attention_mask: [B*G, L]
  → scalar pair score: [B*G]
  → reshape: [B, G]
  → gold candidate index: [B], int64
  → cross_entropy(scores.float(), target): scalar
```

Qwen 점수는 마지막 유효 answer 위치의 `yes logit - no logit`으로 정의한다. sigmoid는 표시용 확률에만 필요하며 ranking CE에는 raw logit 차이를 사용한다. 공식 예시의 left padding을 유지하면 마지막 위치 선택을 일관되게 할 수 있다. BGE/GTE 대조군은 sequence-classification scalar logit을 사용한다. 두 방식 모두 query와 document를 함께 처리하는 reranker지만 decoder의 causal attention과 encoder의 양방향 attention은 다르다.

Qwen 학습에서 full vocabulary logits `[B*G,L,V]`를 불필요하게 보존하면 메모리가 커진다. 구현 시 지원 API를 확인해 마지막 위치만 LM head에 전달하며, 선택한 경로가 공식 채점과 같은 결과와 gradient를 내는지 검증한다. vocab 전체 마지막 위치를 계산하지 않고 yes/no 출력 행만 사용하는 최적화도 별도 수치 일치 확인 후 적용한다.

**리뷰 5개 연결을 우선하는 이유:** 여러 리뷰에 흩어진 규격·용도 단서를 함께 비교할 수 있고 query-product당 한 pair만 계산한다. 반면 리뷰별 방식은 `[B,G,5]` 점수를 만들고 Top-m/mean으로 집계한다. 이 방식은 긴 리뷰 처리와 잡음 제거에 유리할 수 있으나 pair 개수가 5배이며, 실제 시간은 sequence 길이까지 포함해 측정해야 한다. E5에서 Top-3가 좋았다는 결과만으로 cross-encoder에서도 Top-3를 확정하지 않는다.

### 길이 제한

단순히 전체 문자열의 앞 1,536 tokens만 남기면 뒤쪽 리뷰나 상품 필드가 사라질 수 있다. 모델별 tokenizer로 다음 field-aware 시작 예산을 적용한다.

- 각 리뷰 최대 160 tokens × 5 = 800.
- title 96, store 32, features 192, description 256 = 576.
- 나머지 최대 160 tokens는 instruction/template/구분자용으로 예약한다.
- 실제 template 길이를 먼저 계산하고 전체 1,536 이하를 assert한다. 짧은 필드의 남는 예산은 결정적인 규칙으로 긴 필드에 재배분한다. 예약량보다 template이 길면 content budget을 명시적으로 다시 할당한다.
- 첫 비교는 원래 리뷰 순서와 앞부분 유지로 고정한다. head-tail truncation, 리뷰 순서 augmentation은 후속 ablation이다.

각 모델의 tokenizer마다 review별 truncation rate, title/features 보존율, pair p50/p95/p99 길이를 기록한다. 기존 `reports/dense_lengths_20261104.json`은 다른 tokenizer/입력 조건의 결과이므로 새 입력의 길이 근거로 직접 대입하지 않는다. train과 inference는 같은 serializer를 쓴다.

## 4. 후보 수와 negative mining

서로 다른 세 숫자를 config에서 분리한다.

- `candidate_top_k`: 추론 시 query당 rerank할 상품 수, 시작 200.
- `train_group_size`: 한 query의 ranking loss에 들어가는 상품 수, 시작 16.
- `microbatch_queries` / `effective_batch_queries`: GPU forward / optimizer update당 query 수, 시작 1 / 32.

현재 retriever를 고정하고 **train query에서만** negative pool을 만든다. 시작 sampler는 LoRA Top-3 top-200에서 10개, BM25 top-100에서 4개, catalog uniform 1개다. LoRA 10개는 rank 1–50 / 51–200에서 5개씩 샘플링해 최상위 오답만 반복하는 것을 줄인다. 정답과 중복을 모든 source 사이에서 제거하고, pool 부족 시 다른 미사용 후보→uniform 순으로 채운다. epoch/query/seed에 의해 재현 가능한 샘플을 뽑는다. 고정 pool을 epoch마다 다르게 샘플링하는 것과 online mining은 구분한다.

기존 E5 학습의 frozen dense negative 3개를 그대로 재사용하기보다 현재 실제 검색기가 혼동하는 상품을 포함하는 것이 목적이다. 10/4/1이 최적이라는 근거는 아직 없다. 첫 baseline에서는 in-batch negatives를 추가하지 않는다. cross-encoder에서는 다른 query의 상품을 negative로 사용하려면 새로운 pair forward가 필요하므로 bi-encoder처럼 이미 계산한 벡터만으로 공짜로 얻어지지 않는다.

Train에서는 정답을 목록에 추가하되, validation/test 후보에는 정답을 강제로 삽입하지 않는다. train의 원래 retrieval miss 비율도 별도로 남긴다. validation에서 gold가 후보 밖이면 전체 Recall@10 실패로 계산한다.

후보 비교는 dense Top-200을 기준으로 한다. hybrid 후보는 우선 `D200 ∪ BM25 top-100`을 deduplicate해 최대 300개를 만드는 대조군으로 두면 dense200의 gold를 제거하지 않는다. 후보 수가 늘어난 만큼 비용 증가를 함께 보고한다. 고정 예산 200개가 필요하면 동일 union을 사전 고정한 fusion 정책으로 200개까지 줄인 별도 실험을 하고, dense200 대비 후보 누락이 늘지 않았는지 측정한다. Recall@10이 좋은 fusion이 Recall@200도 반드시 좋은 것은 아니다.

후보 200→300은 현재 dense outer coverage를 94.55→96.375%, 즉 1.825%p 높이며 pair 수는 50% 늘린다. 이것은 최종 Recall@10의 보장된 개선량이 아니다. 200개에서도 gold를 올바르게 상위 10개로 보내는 능력을 먼저 확인한다.

## 5. Loss 선택

정답 상품이 하나이므로 첫 loss는 sampled-list CE다. query i의 score를 s(i,j), gold 위치를 y(i)라고 하면:

```text
L_rank = mean_i [-s(i,y(i))/tau + logsumexp_j(s(i,j)/tau)]
tau = 1.0 (첫 실험)
```

이는 50,000개 전체 softmax가 아니라 샘플한 16개 안에서의 경쟁이다. 모델 자체가 여러 문서를 한꺼번에 비교하는 listwise prompting과도 구분한다. 기존 E5의 cosine temperature 0.02는 CE logit 차이에 복사하지 않는다. CE를 FP32로 계산하고 별도 sigmoid/score normalization/clipping은 추가하지 않는다.

| 대안 | 의미와 비교 목적 |
|---|---|
| Balanced BCE | `0.5*softplus(-s_pos) + 0.5*mean_neg(softplus(s_neg))`; query별 평균. pair 관련성 학습의 대조군이며 1:15 불균형으로 negative 수만 지배하지 않게 정의한다. |
| Pairwise logistic / RankNet | `mean_neg softplus(s_neg-s_pos)`; gold와 각 오답의 차이를 직접 학습. CE 이후 필요 시 비교. |
| LambdaLoss 등 | 순위 상단에 더 집중하는 대안. sampled 16개 내 순위와 실제 200개 내 Top-10은 다르므로 첫 실험에서 추가 복잡도를 넣지 않는다. |
| Teacher distillation | 실제 4B teacher 점수와 그 비용이 확보된 이후 검토. 현재 E5 순위 자체를 정답처럼 강제하는 것은 E5 오류를 넘어서려는 목적과 충돌할 수 있다. |

Recall@10은 직접 미분되지 않으며 이 loss들이 Recall@10을 정확히 최적화한다는 뜻은 아니다. 최종 선택은 실제 200개 후보에서의 Recall@10이다. candidate score fusion과 CE-only ranking도 같은 후보에서 inner로 비교한다.

## 6. Category path 활용

**처음에는 category loss를 끄고 순위 학습부터 검증한다.** 같은 category 안에서 정확한 상품 ID를 가려야 하므로 category 관련성이 exact-match positive를 대체하지 못한다.

| 방법 | 판단 |
|---|---|
| Query에 gold category path 추가 | test에서 없으므로 사용하지 않음 |
| 모든 상품에 train gold path를 채워 넣기 | catalog 전체 정답이 없고 train-label availability shortcut을 만들 수 있어 사용하지 않음 |
| 같은 category 상품을 soft positive로 취급 | exact-item Recall@10 목표와 맞지 않아 기본안에서 제외 |
| Query-only category auxiliary head | 첫 category ablation으로 권장 |
| Category로 hard negative 추가 | train에서 경로를 아는 상품에 한해 후속 비교. label이 없는 상품을 다른 category로 간주하지 않음 |
| 예측 category를 입력/점수로 추가 | train-only predictor와 out-of-fold training predictions, 동일 test 경로가 준비된 뒤 별도 비교 |

Auxiliary loss는 query 5개 리뷰만 입력한 공유 backbone hidden `h_q:[B,H]`에 4단계 category head를 붙인다. candidate와 결합한 hidden에는 query와 다른 상품의 정보가 섞이므로 모든 pair에 query category label을 반복하는 설계를 첫 안으로 쓰지 않는다. query-only forward는 query당 한 번 추가한다. frozen E5 특징 위에 head만 학습하면 reranker backbone에 category gradient가 가지 않으므로 원하는 multi-task 학습이 아니다.

```text
L_category = mean_i mean_depth [-log P(c_depth | h_q, gold_parent_prefix)]
L_total = L_rank + lambda_category * L_category
lambda_category ∈ {0, 0.03, 0.1}
```

기존 `CategoryTree`의 full-prefix ID와 child mask 개념을 재사용할 수 있다. category 이름이 같더라도 부모 경로가 다르면 다른 node다. 각 depth CE를 평균하고 기존 E5의 level averaging 의미를 맞춘다. depth 2–4에서 gold parent를 쓰는 것은 **훈련 loss의 conditional factorization**이며, inference에 gold parent를 제공하는 것이 아니다. category head를 추론에 사용할 경우에는 예측 경로/전체 경로 확률로 계산한다. 첫 auxiliary 실험에서는 inference 때 head를 사용하지 않는다.

기존 E5 category head 가중치를 Qwen hidden에 그대로 이식하지 않는다. hidden 차원뿐 아니라 표현 공간이 다르다. 새 head를 학습하고 rank/category loss, shared LoRA gradient norm, category depth별 CE를 기록한다. lambda는 작은 값부터 비교하되 classification accuracy 개선만으로 reranker 개선을 주장하지 않는다.

## 7. Backbone와 실행 시작값

**우선 모델은 Qwen3-Reranker-0.6B.** 일반 Qwen3-0.6B나 Qwen3 embedding checkpoint가 아니라 reranking으로 학습된 checkpoint를 사용한다. 0.6B, 32K context, instruction 지원과 yes/no 점수 방식은 [공식 모델 카드](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)에서 확인했다. 이 과제에서 가장 좋다는 실험 증거는 아직 없다. 공식 포맷을 유지하면서 리뷰→정확한 상품이라는 task instruction을 지정할 수 있어 우선 후보로 제안한다.

[BGE v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)는 scalar sequence-classification logit을 쓰는 encoder 대조군이다. [GTE multilingual reranker base](https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base)는 공식 카드상 306M, 8,192 tokens이며 비용을 우선할 때 비교할 수 있다. GTE의 custom code는 revision을 고정하고 검토한다. 두 모델 모두 실제 이 입력에서의 속도와 품질을 측정해야 하며 parameter 수만으로 속도를 단정하지 않는다.

[Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B)는 후속 품질 대조군이다. 24GB에서의 설정은 실제 sequence 길이와 batch로 smoke해야 하며 LoRA가 activation memory와 추론량까지 제거하지 않는다. 4-bit QLoRA도 자동으로 더 빠른 것은 아니다. 첫 실험부터 4B full fine-tuning을 계획하지 않는다.

Qwen 0.6B의 **미검증 시작 하이퍼파라미터**:

- LoRA rank 16, alpha 32, dropout 0.05, attention q/k/v/o projection 대상. 실제 module 이름/gradient를 로드 후 확인한다.
- BF16, gradient checkpointing, `use_cache=False`; LM head/base weights는 frozen. category를 켜면 새 head는 trainable.
- AdamW, LoRA LR 2e-5, weight decay 0.01, warmup fraction 0.1. category head를 켤 때 head LR 1e-4를 별도 config로 둔다.
- 기본 max grad norm은 null. 근거 없이 clipping/epsilon/추가 normalization을 넣지 않는다.
- 최대 2 epochs, effective 32 queries, 시작 microbatch 1 query × 16 pairs. gradient accumulation 32회. dropout은 train, 검증은 eval/no_grad.
- 하나의 query group을 여러 pair chunk로 나눠도 loss 전까지 graph를 유지하면 전체 activation이 남을 수 있다. 단순 chunking만으로 메모리가 chunk 크기에 비례한다고 주장하지 않는다. 우선 checkpointing과 group/microbatch 축소를 검증한다.

## 8. 실험 순서와 비용

1. **P0 데이터·후보·tokenizer 진단:** canonical hash, 실제 split, 모델 revision, 후보 coverage, field truncation, GPU 100-step smoke. 모델 입력/라벨에 held-out gold category가 들어가지 않게 검사한다.
2. **P1 zero-shot:** 동일 input과 동일 후보로 Qwen0.6B와 encoder 대조군을 inner 고정 subset에서 비용·오류 중심으로 screening한다. 작은 subset 순위만으로 backbone의 fine-tuning 가능성을 확정하지 않는다.
3. **P2 기준 fine-tuning:** Qwen0.6B, group16, sampled CE, category off. epoch 0/1/2의 full inner Recall@10과 효율을 비교한다. 이 실험의 후보와 serializer를 고정한다.
4. **P3 loss/category:** P2와 같은 base initialization, negatives, epoch budget으로 balanced BCE, CE+category 0.03을 각각 비교한다. category가 유망할 때만 0.1을 추가한다.
5. **P4 입력·후보:** 승자에서 1,024/2,048 길이, group8, 필요 시 review-wise aggregation을 한 요소씩 비교한다. candidate100/200/300과 hybrid 보충은 먼저 고정 모델로 비교해 candidate 효과를 분리한다. 후보 정책 변경 후 필요하면 해당 분포로 재학습한다.
6. **P5 최종 확인:** inner에서 고른 설정을 기존 outer에 한 번 적용하고 dense 및 hybrid와 비교한다. 완전 독립 평가로 부르지 않는다. 유망하면 다른 encoder fold까지 맞춘 추가 fold로 확인한다. 최종 full-data refit은 설정 확정 후 별도 artifact로 수행한다.

첫 training epoch의 pair 수는 14,400×16 = 230,400개, optimizer update는 14,400/32 = 450회다. full inner validation은 1,600×200 = 320,000 pairs로 training epoch의 pair 수보다 많다. backward 유무가 달라 실제 시간은 별도지만, full validation을 매 100 step마다 반복하지 않고 우선 epoch 단위로 둔다. 중간 상태 확인은 고정 작은 subset만 사용한다.

Test 전체는 19,858×200 = **3,971,600 pairs**다. 리뷰별 5회 방식은 **19,858,000 pairs**가 된다. 한 번 측정한 end-to-end pairs/sec로 제출 생성 시간을 추정한다. tokenizer, length bucketing, transfer, model forward, serialization을 포함하고 모델명만으로 몇 시간이라고 확정하지 않는다.

필수 metrics: 전체 Recall@10, candidate Recall@K, gold-in-candidate 조건부 Recall@10, MRR@10, 기존 baseline 대비 new hits/new misses, query 단위 paired bootstrap, peak VRAM, pairs/sec, query당 시간. 후보 누락을 제외한 점수만 보고하지 않는다.

## 9. 구현 범위와 검증 계약

실제 구현 시 shared source를 `src/review_matching/`에 두고 notebook/CLI는 같은 코드를 호출한다. 새 reranker config와 run을 만들며 기존 E5 config를 덮어쓰지 않는다. candidate cache는 catalog/query ID 순서, processed hashes, retriever checkpoint, split, mining policy를 함께 고정한다. checkpoint는 adapter/head, optimizer/scheduler/scaler 해당 상태, RNG, epoch/step, config/source identity를 보관한다.

필요한 검증:

- 합성 batch에서 `[B,G,L] → [B*G,L] → [B,G]`, gold exclusion/dedup, deterministic sampling, budget 및 mask 검사.
- 실제 모델의 최소 forward/loss/backward, finite score/loss/gradient, LoRA와 optional category head에 gradient 도달 확인.
- train/eval/dropout 차이, left padding 최종 answer 위치, score dtype/device, checkpoint 재로딩 점수 일치.
- category off에서 held-out category를 읽지 않는 것과 validation/test에 gold 삽입이 없는지 확인.
- epoch 0와 기존 채점 구현의 수치 일치, 전체 후보를 포함한 metric 검증, 100-step GPU smoke 및 throughput.

이 문서 작성 시에는 source integrity, processed schema, 기존 split/결과, 공식 모델 카드와 [cross-encoder loss 문서](https://sbert.net/docs/package_reference/cross_encoder/losses.html)를 확인했다. 현재 확인한 로컬 Python에는 torch/transformers가 없어 새 모델 forward/backward를 실행하지 않았다. reranker 파일 다운로드, AWS 실행, GPU 과금 작업은 시작하지 않았다.
