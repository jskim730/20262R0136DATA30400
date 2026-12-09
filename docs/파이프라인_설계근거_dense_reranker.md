# 최종 파이프라인과 설계 근거: Dense retriever · Reranker 중심

작성 2026-12-04, 갱신 2026-12-09(C_new 반영). 보고서에서 후처리는 방법 한 문단과 최종 결과표의 한 행으로 설명한다. Kaggle 점수는 사용자 보고값이다. 최종 최고값은 public LB에서 골랐다. dev 수치는 반복 사용한 개발셋에서 얻은 탐색 결과다.

**근거 강도 표기**
- **강**: 같은 조건에서 하나만 바꾼 비교이고, query-paired 95% 구간이 0을 제외한다.
- **중**: 비교는 있지만 다른 변경이 섞였거나, 구간이 0을 포함한다.
- **약**: 문헌, 설계 논리, 진단 통계만 있다. 직접 비교가 없다.

## 0. 파이프라인 한눈에 보기

```
테스트 쿼리(리뷰 5개)
 ├─ Stage 1 dense: Contriever-msmarco + LoRA, 리뷰별 token MaxSim → 상품별 Top-3 리뷰 평균
 ├─ Stage 2 dense: 위 epoch 5에서 최신 모델 full-catalog 재마이닝(1+31 negatives)으로 이어 학습
 ├─ BM25 (k1=8, b=1, 상품 title/store/features/description)
 └─ Weighted RRF(c=60; epoch5 0.5 / BM25 0.2 / Stage2 0.3) → 후보 Top-200~500
      └─ Cross-encoder: ModernBERT-base(MS MARCO LambdaLoss 공개 체크포인트)
           ├─ 1차: listwise softmax CE, 1 gold + 7 RRF 순위 구간별 negative, 2 epoch (epoch 2)
           ├─ 문서 확장(D_new): 학습 상품 문서에 그 상품의 학습 리뷰 + 날짜 [YYYY-MM] 첨부, 3 epoch
           ├─ R2: D_new 자기 채점 Top-10 오답으로 1~10위 구간 negative 교체, 1 epoch 이어 학습
           └─ R2_FULL: R2 레시피를 train+dev 20k로 학습 (최종 모델)
                └─ 후처리(F: 형제 리뷰 시간·텍스트 근거 + RRF 순위 → column norm)
```

| 단계 | Kaggle R@10 | 직전 대비 |
|---|---:|---:|
| BM25 | 0.42149 | – |
| Contriever zero-shot | 0.41565 | – |
| Contriever 파인튜닝(epoch 8, Top-3) | 0.56511 | +14.9pp (zero-shot 대비) |
| + BM25 RRF | 0.58193 | +1.7pp |
| ModernBERT zero-shot (RRF Top-30) | 0.32218 | **−26.0pp** |
| ModernBERT 파인튜닝 epoch 2 (RRF Top-200, CE만) | 0.71185 | +13.0pp (RRF 대비) |
| D_new e3 (Stage 2 RRF Top-200, CE만) | 0.78759 | +7.6pp (후보 변경 포함) |
| R2 (CE만) | 0.80048 | +1.3pp |
| R2_FULL Top-200 (CE만) | 0.81105 | +1.1pp |
| R2_FULL Top-500 (CE만) | 0.80924 | −0.18pp |
| R2_FULL Top-500 + 후처리 (strength 2 / 3) | 0.85386 / 0.85768 | +4.462 / +4.844pp |

BM25에서 R2_FULL 순수 CE까지의 변화에는 후보 생성, 모델 학습과 입력 변경이 함께 들어간다. 같은 R2_FULL Top-500 후보에서 융합과 열 정규화를 적용한 결과는 마지막 두 행에서 확인할 수 있다.

## 1. 문제 구조: 설계를 결정한 세 가지 관찰

1. **같은 종류 상품 사이의 구별 문제다.** Stage 1 epoch 5에서 카테고리를 아는 Top-1 오답 794개 중 557개(70.2%)가 정답과 같은 leaf path였다. 11~200위 실패군에서도 69.6%였다. 그래서 negative도 "같은 종류의 비슷한 상품"이어야 학습 신호가 생긴다(§2.4, §3.4).
2. **후보 회수와 상위 정렬은 다른 병목이다.** Epoch 5에서 Top-200 안에 있지만 Top-10 밖인 쿼리가 772개, Top-200 밖이 147개였다. 그래서 retriever의 checkpoint는 R@200으로 고르고, 정렬은 cross-encoder에 맡기는 2단 구조를 택했다(§2.6).
3. **학습 리뷰가 있는 후보 상품에는 비교 단서가 생긴다.** 개발 평가에서는 45%가 학습 상품과 겹치는 조건을 모의했다. 해당 조건에서 정답의 학습 리뷰 첨부 여부와 질의 형식에 따라 성능 변화가 달랐다(§3.5). 테스트의 실제 상품 중첩률은 미확인이다.

## 2. Dense retriever

### 2.1 Backbone: `facebook/contriever-msmarco` + LoRA

| 주장 | 근거 | 강도 |
|---|---|---|
| 허용된 체크포인트 중 MS MARCO로만 파인튜닝된 검증 가능한 retriever다 | 교수님 기준(공개 검증 가능한 파인튜닝 데이터, Amazon 데이터 금지). E5 v2는 금지되었다 | 규정 |
| zero-shot으로는 BM25 수준이므로 도메인 학습이 필수다 | zero-shot val R@10 39.15%, Kaggle 0.41565, BM25 0.42149 | 강 |

LoRA(r=8, query·value)는 12GB GPU 예산 안에서 리뷰 5개 × 상품 8개 그룹을 학습하기 위한 선택이다. 용량을 비교한 실험은 없다(약).

### 2.2 리뷰별 인코딩 + 상품별 Top-3 리뷰 집계

리뷰 5개를 하나로 이어 붙이지 않고 각각 인코딩한다. 상품 점수는 다섯 리뷰 점수 중 상위 3개의 평균이다.

| 집계(val 2,000) | zero-shot R@10 | epoch 5 R@10 | epoch 5 R@100 | epoch 5 R@500 |
|---|---:|---:|---:|---:|
| max | 35.75 | 46.20 | 79.85 | 93.35 |
| Top-2 평균 | **39.15** | 51.75 | 85.40 | 96.05 |
| **Top-3 평균** | 38.55 | **54.05** | **87.30** | **96.60** |
| 전체 평균 | 37.60 | 53.25 | 86.40 | 96.45 |

- 표의 epoch 5 비교에서 Top-3가 각 깊이에서 가장 높았다. 같은 모델·같은 점수에서 집계만 바꾸면 max 대비 R@10이 +7.85pp였다. 학습에도 Top-3를 사용했으며, 이 행은 동일 점수 재집계 결과다.
- 해석: 리뷰 하나는 상품의 일부 측면만 말한다(배송, 크기, 용도 등). 그래서 max는 우연히 한 리뷰가 맞은 오답에 약하고, 전체 평균은 상품과 무관한 리뷰에 희석된다. Top-3는 그 사이다.

### 2.3 Token MaxSim(late interaction)과 리뷰 길이 정규화

$m(r,d)=\frac1{|r|}\sum_i\max_j z_{ri}^\top z_{dj}$, 128차원 projection.

- 리뷰 토큰 평균은 긴 리뷰가 합계 규모만으로 Top-3에 드는 것을 막는 장치다. 설계 논리이고, 비교 실험은 없다(약).
- **12/4 dense ablation:** 동일한 held-out 질의 2,000개와 카탈로그에서 epoch 5 MaxSim의 R@200은 92.65%, pooled는 88.95%였다. pooled의 −3.70pp 차이는 사전등록 기준(1pp)을 넘었다. R@10도 54.05%에서 48.40%로 하락했다. 결과는 해당 학습·평가 조건과 단일 시드에 한정한다. [Dense ablation 결과](../reports/dense_ablation_category_pooled_20261204.json)

### 2.4 Loss와 negative curriculum

Loss는 $\mathcal L=\mathrm{CE}(S/\tau,0)+0.1\,\mathcal L_{q,path}+0.1\,\mathcal L_{d^+,path}$, τ=0.05, 그룹은 1 gold + 7 negatives다.

| Epoch | Random | BM25 | Dense/MaxSim | 같은 leaf path |
|---|---:|---|---|---:|
| 1–2 | 4 | 3 (31–100위) | 0 | 0 |
| 3–4 | 2 | 2 (1–30위) | 3 (frozen 11–100위) | 0 |
| 5–8 | 1 | 1 (1–30위) | 2 (epoch 4 MaxSim 상위 20) | 3 (epoch 4 기준 상위 10) |

| val 2,000 | R@10 | R@100 | R@200 |
|---|---:|---:|---:|
| frozen | 40.60 | 77.60 | 85.45 |
| epoch 2 | 43.90 | 80.10 | 89.05 |
| epoch 4 | 42.75 | 77.65 | 85.30 |
| **epoch 5** (same-path·모델 기반 hard negative 시작) | **54.05** | **87.35** | **92.65** |
| epoch 8 | 54.85 | 86.55 | 91.50 |

- **주장:** 쉬운 negative에서 어려운 negative로 가는 curriculum이 효과적이었다. 특히 같은 leaf path negative를 넣은 직후 epoch 4 → 5에서 R@10 +11.3pp, R@200 +7.35pp 올랐다. **중**: 같은 시점에 negative 종류, 비율, 모델 기반 재채점이 함께 바뀌었다. 커리큘럼이 없는 대조군도 없다.
- §1의 관찰 1(오답의 70%가 같은 leaf)이 same-path negative의 동기다. 이 연결은 보고서에서 가장 설득력 있는 서술 축이다.
- listwise softmax CE와 τ=0.05: 점수 차가 0.05인 negative는 softmax 분자가 gold의 약 0.37배, 0.20 차이면 0.018배다. 그래서 gold에 가까운 negative만 gradient를 받는다. 이것이 hard negative가 필요한 수학적 이유다(약, 설계 논리).
- **12/4 category ablation:** 같은 held-out 질의 2,000개의 epoch 5에서 보조 CE 제거 시 R@200은 92.65% → 91.80%(−0.85pp), R@10은 54.05% → 54.25%(+0.20pp)였다. 단일 시드에서 사전등록 기준 1pp 이상의 차이는 관찰되지 않았다. [Dense ablation 결과](../reports/dense_ablation_category_pooled_20261204.json)

### 2.5 Checkpoint 선택 기준: R@10이 아니라 R@200

| epoch 5 → 8 | 새 hit | 새 miss | 변화 | 95% 구간 |
|---|---:|---:|---:|---|
| R@10 | 81 | 65 | +0.80pp | [−0.35, +1.95] |
| R@100 | 21 | 37 | −0.80pp | [−1.55, −0.05] |
| R@200 | 14 | 37 | **−1.15pp** | **[−1.85, −0.45]** |

- 후반 학습은 상위 정렬을 조금 높였지만(유의하지 않음) 후보 회수는 유의하게 줄였다. reranker가 뒤에 붙으므로 retriever는 R@200으로 고른다. **강**.
- Kaggle에서 epoch 8 Top-3 단독(0.56511)을 냈던 것은 retriever 단독 제출용 선택이었다. 2단 파이프라인에서는 epoch 5를 쓴다.

### 2.6 Stage 2 dense와 하이브리드 후보

| val 2,000 | R@10 | R@50 | R@100 |
|---|---:|---:|---:|
| BM25 | 39.15 | 66.90 | 77.25 |
| Stage 1 epoch 5 | 54.05 | 78.35 | 87.35 |
| Stage 2 epoch 4 (단독) | 50.25 | 73.30 | 83.30 |
| epoch 5 + BM25 RRF | 56.50 | 80.70 | 89.45 |

- **BM25 결합:** RRF가 R@200을 92.65% → 93.75%로, R@10을 +2.45pp 올렸다. epoch 5 Top-200에서 빠진 147개 중 44개를 BM25 Top-100이 회수했다. Kaggle에서는 dense 단독(epoch 8) 0.565, RRF(epoch 5 + BM25) 0.582였다. 체크포인트가 달라 참고값이다. **중**(RRF 가중치는 같은 val에서 10개 조합 중 골랐다).
- **Stage 2 dense(1+31 negatives, 최신 모델 재마이닝)는 단독으로는 더 나빴다**(R@10 −3.8pp, R@100 −4.05pp). 그러나 세 번째 RRF 소스로 넣자 5-review dev 후보 회수가 1,876 → 1,905개(R@200 93.8% → 95.25%)로 늘었다. 단독 성능이 낮아도 다른 오류를 내는 소스는 후보 생성에 쓸모가 있다. **중**. 앙상블 다양성 논리로 서술한다.
- 후보 단계의 상한: 5-review dev에서 RRF R@200은 95%다. 그런데 CE가 101~200위 정답을 Top-10으로 끌어올리는 비율은 약 22%다. 후보를 더 늘려 얻을 R@10은 1pp 이하로 계산된다. 이후의 노력을 reranker에 집중한 근거다(**강**, dev 계산).

## 3. Reranker (Cross-encoder)

### 3.1 왜 cross-encoder를 붙였나, 왜 파인튜닝이 필수인가

| 조건 | Kaggle R@10 |
|---|---:|
| RRF 후보 순서 그대로 | 0.58193 |
| LambdaMART(검색 점수·순위 특징 16개) | 0.63379 |
| ModernBERT zero-shot (Top-30) | 0.32218 |
| SimLM zero-shot (Top-30) | 0.39107 |
| **ModernBERT 파인튜닝 epoch 2 (Top-200)** | **0.71185** |

- MS MARCO로 학습된 공개 reranker는 "리뷰 묶음 → 상품" 매칭으로 전이되지 않는다. zero-shot은 RRF보다 19~26pp 낮다. 질의와 문서의 형식이 웹 검색과 다르기 때문이다. **강**.
- 파인튜닝한 CE는 같은 후보 체계의 LambdaMART보다 +7.8pp 높다. dev select 1,000(RRF Top-200, 후보 회수 93.2%)에서 epoch 2 CE의 R@10은 0.694였다. 같은 체계 RRF의 dev 2,000 R@10은 56.5%다. 검색 점수만 쓰는 학습형 결합(LTR)으로는 얻을 수 없는, 리뷰와 상품 본문의 직접 상호작용이 필요하다는 근거다. **강**.

### 3.2 Backbone: ModernBERT-base LambdaLoss 공개 체크포인트

- **긴 입력:** 리뷰 5개를 이은 질의와 상품 문서를 합친 pair의 길이는 수백~수천 토큰이다. zero-shot 실행에서 SimLM(512)은 595,740쌍 중 474,077쌍(79.6%)이 잘렸다. ModernBERT(1,536)는 40,852쌍(6.9%)만 잘렸다. 문서 확장(§3.5)에서는 질의 5개와 참조 5개를 합친 pair의 중앙값이 1,214토큰이다. 8K 위치 처리가 가능한 encoder가 필요했다. **중**(길이 측정은 강하지만, 두 모델을 파인튜닝해서 비교하지는 않았다).
- **적격성:** MS MARCO labeled-list로만 학습되었다는 공개 이력이 있고, 150M 파라미터라 12GB TITAN Xp와 L4에서 학습·채점할 수 있다.
- **빈 칸:** SimLM과 Ettin 파인튜닝 비교는 없다. zero-shot에서는 SimLM이 더 높았다(0.391 대 0.322). 따라서 "ModernBERT가 더 나은 모델"이라는 주장은 하지 않는다. "긴 입력을 자르지 않고 읽을 수 있는 허용 모델"로 서술한다.

### 3.3 Loss: listwise softmax CE (그룹 8)

- 그룹 logit `[B,8]`에 `cross_entropy(·, gold_index)`를 적용한다. dense와 같은 목적함수 계열이고, 쿼리당 정답이 하나인 과제 구조(Recall@10, 1-of-N)와 바로 대응한다. 초기화는 LambdaLoss 체크포인트다(MS MARCO 순위 학습으로 이미 정렬된 점수 척도에서 출발).
- **빈 칸:** pointwise BCE나 LambdaLoss와의 직접 비교는 없다. 근거 강도는 **약**(설계 논리)이다. §6의 우선 ablation 1번이다.

### 3.4 Negative 설계: 순위 구간 층화 + 자기 재마이닝

1차 학습의 negative 7개는 RRF 순위 구간에서 뽑는다: 1~10위 3개, 11~30위 2개, 31~100위 1개, 101~200위 1개. 추론 때 CE가 실제로 보는 Top-200 분포를 학습 때도 보게 하려는 설계다.

**같은 부모(epoch 2)에서 1 epoch 이어 학습한 비교 (dev select 1,000, RRF Top-200):**

| 이어 학습 | R@10 | 초기 대비 | 95% 구간 |
|---|---:|---:|---|
| 초기 epoch 2 | 0.694 | – | – |
| RRF 층화 negative 그대로 (대조) | 0.701 | +0.7pp | [−0.2, +1.6] |
| **CE 자신의 Top-7 오답만** | 0.674 | **−2.0pp** | [−4.3, +0.3] |

- CE가 가장 헷갈린 7개만 쓰면 R@1은 오르지만(0.343 → 0.378) R@10은 떨어진다. 그 negative 126,000개 중 54,378개(43%)가 이미 gold보다 높은 점수였고, 5,848개 쿼리는 7개 모두 gold보다 높았다. 같은 leaf의 거의 동일한 상품(false negative에 가까운 후보)에 과하게 밀어내는 신호가 실린 것으로 해석한다. **중**.

**D_new 이후 같은 부모에서 1 epoch 이어 학습 (45% 겹침 dev 평가 절반 1,000):**

| 팔 | negative | CE R@10 | CE+F R@10 |
|---|---|---:|---:|
| D_new e3 | – | 0.655 | 0.655 |
| R1 | 기존 층화 그대로 (더 학습만) | 0.654 | 0.652 |
| **R2** | **1~10위 구간 3개만** D_new 자기 채점 Top-10 오답에서 균등 추출, 나머지 구간 유지 | **0.662** | **0.675** |

- R2 대 R1: CE+F +2.3pp, 95% 구간 **[+1.0, +3.7]**. 더 학습만 하는 것(R1)은 0이었다. 이득은 negative 교체에서 나온다. **강**.
- 이전 epoch 2 실험에서 Top-7만 사용한 모델은 같은 부모의 RRF 층화 이어 학습보다 R@10이 2.7pp 낮았다(95% 구간 [−5.0, −0.4]). D_new 이후 실험에서는 순위 층화를 유지하고 상위 구간만 교체한 R2가 R1보다 높았다. 두 비교의 부모 체크포인트와 평가 조건을 각각 표시한다.
- Kaggle: R2 raw 0.80048 대 D_new 0.78759(+1.29pp)다. 다만 R1은 Kaggle에 내지 않았으므로 "추가 학습 포함" 비교다.

### 3.5 문서 확장(D_new): 학습 상품 문서에 학습 리뷰와 날짜를 붙인다

학습 상품(18k)의 문서 뒤에 `Reviews:`와 그 상품의 학습 리뷰를 붙이고, 각 리뷰 앞에 `[YYYY-MM]`을 붙인다. 테스트 쿼리의 정답이 학습 상품이면 CE가 해당 상품의 학습 리뷰를 직접 읽고 비교할 수 있다.

**지름길 차단 설계(방법론 기여):**
- 학습 때 정답에만 첨부가 붙으면, 모델은 내용이 아니라 "첨부가 있는 후보 = 정답"을 배운다.
- 그래서 negative 7개 중 하나를 균등하게 뽑아, **그 negative의 첨부 여부를 정답에도 적용**한다. 그러면 첨부 가능한 negative가 m개일 때 P(정답 첨부)=m/7이고, 첨부 후보 중 정답 비율은 12.57%로 전체 정답 비율 12.5%와 같아진다. 첨부 여부 자체는 정답 정보를 주지 않는다.
- 질의 리뷰 수 k를 {2,3,4,5}에서 뽑는다(0.1875/0.375/0.1875/0.25). 남은 5−k개를 정답 첨부에 쓰고, k=5 그룹은 전부 첨부 없이 둔다. 테스트 형식(리뷰 5개 질의)을 잊지 않게 하기 위한 장치다.

**결과 — 이득과 비용이 함께 있다:**

| 평가 (B0 = 기존 epoch 2, 같은 Stage 2 RRF 후보) | D_new − B0, CE만 | 95% 구간 |
|---|---:|---|
| 45% 겹침 dev, 전체 1,000 | **+8.0pp** | [+5.5, +10.5] |
| └ 정답 상품 리뷰가 첨부된 450 | **+20.4pp** | [+16.0, +24.9] |
| └ 첨부 없는 550 | −2.2pp | [−4.5, +0.2] |
| 5-review dev 2,000 (첨부 없음, 테스트 질의 형식) | **−5.75pp** | **[−7.15, −4.40]** |

- D_new와 B0의 순수 CE 비교에서 첨부가 있는 겹침 질의의 R@10은 +20.4pp, 리뷰 5개를 사용한 무첨부 진단의 R@10은 −5.75pp였다. 비교 모델의 학습 조건도 달랐다. 초기 CE의 0.71185에서 D_new의 0.78759로 오른 Kaggle 비교에는 Stage 2 RRF 후보 변경이 포함되며, 테스트에서 각 집단의 기여는 미확인이다. [D_new 개발 평가](../runs/docexp_s2rrf_assessment/summary.json)
**C_new 대조군 (2026-12-07 Kaggle).** C_new는 D_new와 같은 초기화, 학습량, 질의 길이 k 분포로 학습하고 첨부와 날짜만 끈 모델이다. epoch는 dev fit 분할(45% 겹침, 1,000개)의 융합 R@10으로 골랐다(C_new epoch 2, D_new epoch 3). 두 모델 모두 같은 Stage 2 RRF Top-200 후보(동일 sha256)에서 채점했다.

| 비교 (같은 Stage 2 RRF Top-200) | C_new e2 | D_new e3 | D_new − C_new |
|---|---:|---:|---:|
| Kaggle, CE만 | 0.69785 | 0.78759 | **+8.97pp** |
| Kaggle, column norm → 융합(`ce_text_time`, strength 2) | 0.79433 | 0.82425 | **+2.99pp** |
| dev fit 1,000, CE만: 전체 | 0.545 | 0.645 | +10.0pp |
| └ 겹침 450 | 0.533 | 0.778 | +24.4pp |
| └ 비겹침 550 | 0.555 | 0.536 | −1.8pp |

- **주장:** 같은 학습 조건에서 첨부와 날짜를 켜면 테스트 R@10이 순수 CE 기준 +8.97pp 오른다. 후처리 뒤에도 +2.99pp가 남는다. **강**(matched control, 같은 후보, 단일 시드). 후처리가 형제 리뷰 근거를 따로 쓰기 때문에, 후처리 뒤에는 차이가 줄어든다.
- **−5.75pp의 원인에 대한 단서:** dev 비겹침 질의에서 D_new는 C_new보다 1.8pp 낮을 뿐이다. 반면 C_new는 이미 B0보다 약하다. C_new의 Kaggle 순수 CE 0.69785는 이전 후보에서 채점한 B0의 0.71185보다도 낮다. 따라서 5-review 무첨부 진단의 −5.75pp는 대부분 k 분포를 바꾼 학습 방식에서 오고, 첨부 의존이 차지하는 몫은 작다고 본다. **약**: dev fit 분할은 3-review 질의이고 epoch 선택에도 쓴 분할이다. 신뢰구간도 없고, B0과의 Kaggle 비교는 후보가 다르다. C_new를 5-review dev로 채점하지 않았으므로, 보고서에서는 가설로만 쓴다.
- [C_new Kaggle 기록](../reports/cnew_kaggle_top200_20261207.json) · [epoch 선택](../runs/docexp_s2rrf_selection_cnew/summary.json) · [C_new 학습 기록](../runs/docexp_c_new/summary.json) · [사전등록](최종_ablation_AWS_실행.md)

### 3.6 학습량, 데이터 양, 테스트 쿼리 SSL

| 비교 | 결과 | 해석 | 강도 |
|---|---|---|---|
| R1 (D_new에서 1 epoch 더) | dev CE+F 0.655 → 0.652 | 단순 추가 학습은 이득 없음 | 강 |
| R3_RAW (R2 + 테스트 쿼리 soft 증류, raw 교사) | Kaggle raw 0.80219 대 R2 0.80048 (+0.17pp) | 관측 개선이 사전 기준 +0.5pp 미달 | 중 |
| R3 (column norm 교사 증류) | raw +0.66pp, 후처리 후 +0.12pp | 후처리까지 적용한 조건에서 개선 폭이 작았다 | 중 |
| R2_FULL (18k → 20k 학습) | Kaggle raw 0.80048 → 0.81105 (+1.06pp) | 데이터 11% 추가가 raw 기준 유효 | 중 (seed 1개) |

- R2_FULL의 이득은 후처리 후 +0.08pp로 줄었다(Top-200, 같은 순서). raw 개선의 상당 부분이 후처리가 이미 하던 일과 겹친다.
- R3 계열은 테스트 리뷰를 이용한 자기학습 시도로 한 문장에 정리한다. 위 수치는 같은 Top-200에서 각 제출의 관측 차이다.

## 4. 보고서의 주장과 근거

- MaxSim은 matched epoch 5 실험에서 pooled보다 R@200이 3.70pp 높았다. Category 보조 손실의 관측 변화는 사전등록 기준 이하였다.
- Listwise CE 선택은 질의당 정답이 하나인 과제 구조에 근거한다. 동일 조건의 BCE·LambdaLoss 비교와 파인튜닝된 SimLM 비교는 미실시다.
- 문서 확장 계열의 개발 결과에는 평가별 질의 리뷰 수, 첨부 조건, B0 대 D_new 비교라는 정보를 함께 쓴다. 첨부·날짜의 효과는 matched control인 C_new 대비 Kaggle 순수 CE +8.97pp로 쓴다(§3.5).
- Epoch 4 → 5 상승은 같은 leaf 경로 오답을 포함한 학습 단계의 전환과 함께 관찰됐다. 오답 종류, 비율, 재채점 설정이 동시에 바뀌었다.
- RRF 가중치, 집계, 깊이를 선택한 dev 지표는 탐색 결과로 보고한다.
- strength 3(0.85768)은 public LB로 고른 값이라고 밝힌다.

## 5. 후처리 (보고서에서는 축약)

| 단계 | 내용 | Kaggle 기여 (대표값) |
|---|---|---|
| F | 형제 리뷰 근거(시간 거리, TF-IDF 꼬리) + CE 순위·gap + RRF 순위의 logistic 결합. dev 겹침 모의에서 적합 | 기여 +2.0pp (R2_FULL Top-200 raw → +F) |
| Column norm | 다른 테스트 쿼리가 많이 가져간 상품을 낮추는 transductive 보정 | F 위에 +1.7pp (F→CN, Top-200) |
| 후보 깊이 500 | 같은 후처리에서 Top-200 → Top-500 | +0.6pp |
| Sinkhorn 할당 | 용량 1 제약만 강제 | −1.4pp, 기각 |

보고서 본문은 점수 결합 후 전체 테스트 질의의 후보 점수로 열 정규화를 적용한다는 한 문단으로 압축한다. 전체 성능표에는 R2_FULL Top-500의 raw → 보정 결과(0.80924 → 0.85768)를 한 행에 둔다. 후보 깊이 비교에는 Top-200 raw 0.81105와 강도 2의 Top-200 → Top-500 결과(0.84771 → 0.85386)를 함께 쓴다.

## 6. 근거 빈 칸과 우선순위 (보고서 주장 강화용)

비용 대비 보고서 가치를 기준으로 순위를 매겼다. 모두 기존 split과 dev select/assessment를 쓰고, 사전등록한 뒤 한 번 비교한다.

| 순위 | 실험 | 답하는 질문 | 비용 | 비고 |
|---|---|---|---|---|
| (완료) | ~~C_new 대조군~~ | 같은 학습 조건에서 첨부·날짜의 공동 기여 | 2026-12-07 Kaggle: 순수 CE +8.97pp | §3.5. C_new 5-review dev 채점은 선택 사항이며, −5.75pp 원인 가설을 검증할 때만 필요하다 |
| 2 | **Reranker loss ablation**: listwise CE 대 pointwise BCE | §3.3의 loss 선택 근거 | 공개 체크포인트에서 1 epoch × 2팔, 각 약 2h(L4) + dev 1,000 채점 | 같은 negative와 그룹을 쓰고 loss만 바꾼다 |
| 3 | **Negative 구성 ablation**: random 7 / BM25 7 / RRF 층화 7 | 층화 설계의 근거 | 1 epoch × 2팔 추가 (층화는 기존 run 재사용) | hardest-only는 이미 있다(−2.0pp) |

2·3번은 epoch 2 계열의 설계 비교다. MaxSim·pooled와 category CE 비교 결과는 §2.3–2.4에서 보고한다.

## 7. 출처

- Dense: [Contriever_MaxSim_Curriculum.md](Contriever_MaxSim_Curriculum.md), [Contriever_Stage2_실험설계_20261116.md](Contriever_Stage2_실험설계_20261116.md) §2–3, `runs/contriever_aggregation_gpu_results/development_metrics.json`, `runs/contriever_hybrid_validation_20261117/comparison.md`
- Reranker 선택·zero-shot: [reranker_candidates_20261118.md](../reports/reranker_candidates_20261118.md), [reranker_zero_shot_kaggle_20261119.json](../reports/reranker_zero_shot_kaggle_20261119.json), [modernbert_epoch2_kaggle_20261124.json](../reports/modernbert_epoch2_kaggle_20261124.json)
- Hardest-only 이어 학습: `runs/modernbert_stage2_titan_dev_select/summary.json`, `runs/modernbert_stage2_hard_top7_20261124/summary.json`
- 문서 확장: [문서확장_CE_실험_설계.md](문서확장_CE_실험_설계.md) §3, `runs/docexp_s2rrf_assessment/summary.json`
- R1/R2/R3: [D_new_후속_실험설계.md](D_new_후속_실험설계.md), [R3_RAW_이후_실험설계.md](R3_RAW_이후_실험설계.md) §2.1, `runs/dnew_continuation_dev_comparison_20261129/summary.json`
- Kaggle 전체: [reports/experiments.csv](../reports/experiments.csv)
