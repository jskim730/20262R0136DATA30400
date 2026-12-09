# Contriever Stage 2: 지난 결과에 근거한 실험 설계

> 개발 당시 기록이다. 본문의 명령과 `src/`·`scripts/` 경로는 정리 전 구조(commit `5d73d4f`) 기준이며, 현재 실행 방법은 [최종 제출 재현 안내](R2_FULL_재현.md)를 따른다.

> **실행 계획 갱신:** 성능 개선을 우선하는 현재 계획은 [Contriever Stage 2 성능개선 계획](Contriever_Stage2_성능개선_계획_20261116.md)을 따른다. 아래 1–3절의 측정 결과는 유효하다. 아래 4–8절의 원인별 비교 학습안은 이전 제안으로 보존하며 필수 실행 목록으로 사용하지 않는다.

작성: 2026-11-16 KST. **설계 단계이며 새 학습·추론 코드는 구현하지 않았다.** 여기서 Stage 2는 완료된 8 epoch 파인튜닝 이후의 새 실험을 뜻한다. 기존 curriculum의 epoch 3–4 단계와 구분한다.

**권장 출발점은 epoch 5의 `best.pt`다. 먼저 negative의 최신성과 검색 범위를 분리해서 검증하고, 그다음 후보 경계와 같은 카테고리 안의 상품 구별을 개선한다.** Epoch 8에서 단순히 학습을 더 이어가는 것은 우선순위가 낮다.

## 1. 확인한 자료와 비교 조건

- 결과: `runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz` 안의 config, inputs, splits, summary, frozen ranks, 6개 validation NPZ, mining pool, checkpoint.
- 실제 완료 상태: `smoke=false`, 18,000 train / 2,000 validation, 50,000 catalog, epoch 1–8 완료, optimizer update 4,504회, FP32 training. Config의 `until_epoch=6`보다 실제 완료 기록과 epoch 8 결과를 우선한다.
- `best.pt`의 epoch가 5이고 모든 학습 파라미터가 `epoch_05.pt`와 동일함을 확인했다. 각 validation의 identity도 해당 checkpoint SHA-256과 일치한다.
- 모든 epoch의 저장 gold rank에서 지표를 재계산했다. Query/catalog 순서, Top-300과 gold rank의 일치, finite score, 후보 중복 여부를 검증했다.
- Processed catalog/train 데이터와 split hash, BM25 cache hash가 서버 결과와 일치한다. `data/source_manifest.json`의 원본 7개도 모두 일치한다.
- 학습 source와 배포 ZIP을 비교했다. 세 파일에 frozen encoding 진단·진행 로그 차이가 있지만, 확인한 ranking loss, MaxSim, mining, negative sampling의 의미는 같다. 결과 아카이브에는 실행 source snapshot과 전체 train log가 없으므로 서버에서의 모든 수정·runtime을 소급 확정하지는 않는다.
- 원문 리뷰·상품 텍스트는 로컬 길이 계산에만 사용했다. 문서와 분석 출력에는 집계 통계만 포함한다.

분석 수치와 해시는 [진단 JSON](../reports/contriever_stage2_diagnostics_20261116.json)에 저장했다. 분석 재실행용 스크립트는 `tmp/analyze_contriever_stage2_20261116.py`다. 이 스크립트는 기존 결과를 읽고 JSON을 쓰며 모델 학습이나 새 retrieval inference를 실행하지 않는다.

## 2. 지난 학습은 무엇을 개선했고, 어디서 멈췄나

같은 validation 2,000개와 catalog 50,000개에서의 수치다. Recall 단위는 %다. Frozen은 기존 pooled raw-dot Top-3이고, 학습 모델은 token MaxSim Top-3이므로 frozen 대비 변화는 학습·구조 변경을 합친 효과다.

| 모델 | R@10 | R@100 | R@200 | R@300 |
|---|---:|---:|---:|---:|
| Frozen Contriever | 40.60 | 77.60 | 85.45 | 89.50 |
| Epoch 2 | 43.90 | 80.10 | 89.05 | 92.00 |
| Epoch 4 | 42.75 | 77.65 | 85.30 | 88.25 |
| **Epoch 5** | **54.05** | **87.35** | **92.65** | **94.75** |
| Epoch 6 | 54.40 | 86.65 | 92.05 | 93.95 |
| Epoch 7 | 54.40 | 86.65 | 91.80 | 93.90 |
| Epoch 8 | 54.85 | 86.55 | 91.50 | 93.95 |

Epoch 5는 frozen 대비 R@10 +13.45%p, R@200 +7.20%p다. 충분히 유효한 baseline이다. 특히 hard-negative 단계에 진입한 epoch 4→5에서 R@200이 +7.35%p 상승했다. 다만 negative 종류·비율·모델 기반 재채점이 함께 바뀌었으므로 이 상승을 same-path 하나의 효과로 단정할 수 없다.

Epoch 5→8의 변화는 다음과 같다.

| 지표 | 새로 맞힌 쿼리 | 새로 놓친 쿼리 | 순변화 | Query-paired bootstrap 95% 구간 |
|---|---:|---:|---:|---:|
| R@10 | 81 | 65 | +0.80%p | −0.35 ~ +1.95%p |
| R@100 | 21 | 37 | −0.80%p | −1.55 ~ −0.05%p |
| R@200 | 14 | 37 | −1.15%p | −1.85 ~ −0.45%p |

Bootstrap은 seed 42, 20,000회이며 같은 쿼리의 두 결과를 함께 resample했다. 이미 checkpoint 선택에 사용한 validation에서의 사후 분석이므로 구간은 관측 변화의 불확실성을 설명한다. 모델 선택 편향이나 다른 seed의 학습 변동까지 보정하는 확증 통계는 아니다.

**후반부에서는 상위 순위가 조금 개선되는 동안 후보 회수 범위가 줄었다.** 새로 R@200에서 탈락한 37개 중 32개는 epoch 5의 101–200위, 나머지 5개는 11–100위였다. R@10 상승만을 보고 epoch 8을 채택할 근거는 부족하다.

## 3. 현재 부족한 부분: 관측과 가설을 구분

### 3.1 후보 안에 있지만 정확한 상품을 위로 올리지 못하는 문제

Epoch 5의 정답 순위 분포:

| 정답 순위 | 쿼리 수 | 의미 |
|---|---:|---|
| 1–10 | 1,081 | 현재 최종 검색 성공 |
| 11–100 | 666 | 후보 안에서의 순위 개선 여지 |
| 101–200 | 106 | R@200 경계의 회수 능력을 보존해야 함 |
| 201–300 | 42 | 비교적 가까운 후보 누락 |
| 301–50,000 | 105 | 더 깊은 검색 실패 |

Top-200 안에 있으나 Top-10에는 없는 쿼리는 **772개**, Top-200 밖은 **147개**다. Reranker를 붙일 계획에서는 전자의 상당 부분을 reranker가 다룰 수 있다. Retriever Stage 2는 147개 누락을 줄이면서 기존 1,853개 후보 hit를 유지하는 것을 우선한다. Reranker 없이 제출한다면 R@10을 별도 primary로 삼아야 한다.

카테고리가 알려진 Top-1 오답 794개 중 557개(70.15%)는 정답과 정확히 같은 leaf path다. 11–200위 실패군에서는 카테고리를 아는 Top-1 후보 385개 중 268개(69.61%)가 같은 leaf다. 즉, **같은 종류의 상품들 사이에서 정확한 상품을 구별하는 능력**이 중요한 문제다.

반면 Top-200 누락군에서는 알려진 Top-1 후보 81개 중 같은 leaf가 38개(46.91%)다. 따라서 후보 누락까지 same-path negative만으로 해결하려고 하면 안 된다. 카테고리 밖의 혼동도 함께 다뤄야 한다.

카탈로그 50,000개 중 정답 라벨로 카테고리를 확인할 수 있는 상품은 20,000개뿐이다. 위 비율은 **카테고리가 알려진 후보에 조건부인 통계**이며 전체 오답 비율로 일반화할 수 없다. Validation gold category는 이 오프라인 진단에만 사용했다.

### 3.2 현재 모델이 실제로 틀리는 후보와 학습 negative 사이의 차이

코드와 pool에서 직접 확인한 사실:

1. Epoch 5–8의 pool은 epoch 4 checkpoint로 한 번 생성했다. Pool identity도 해당 checkpoint와 일치한다.
2. Global 후보는 frozen pooled Contriever Top-100 ∪ BM25 Top-100 내부에서만 MaxSim으로 재정렬한다. 쿼리별 pool 크기는 최소 110, 중앙값 161, 최대 200개다.
3. 실제 global negative 2개는 그 pool의 상위 20개에서 뽑는다. Same-path 3개도 고정 pool 상위 10개에서 뽑는다.
4. Positive, validation gold, 중복 후보가 mining pool에 섞인 오류는 발견하지 않았다.

따라서 **고정 pool에 적응했거나 현재 MaxSim의 새로운 고득점 오답이 pool 밖에 남아 있을 가능성**이 있다. 하지만 epoch별 train loss, margin, gradient, 현재 모델의 full-catalog train ranks가 없어 원인으로 확정할 수는 없다.

Stage 2에서 가장 먼저 검증할 가설은 두 가지다. “같은 후보를 최신 모델로 다시 정렬하는 것만으로 개선되는가”, “후보 탐색 범위 자체를 현재 모델의 전체 카탈로그 검색으로 바꿔야 개선되는가”. 두 변경을 분리해서 비교한다.

### 3.3 다른 검색 신호가 회수하는 정답을 일부 잃었다

- Epoch 5의 Top-200 누락 147개 중 **49개는 frozen Contriever의 Top-200에서 회수**됐다.
- **44개는 BM25 Top-100에서 회수**된다. 두 숫자는 겹칠 수 있어 합산하지 않는다.
- MaxSim Top-200 ∪ BM25 Top-100의 coverage는 94.85%다. 최대 300개 후보의 합집합 수치여서 200개 예산의 성능으로 부르면 안 된다.

저장된 후보를 이용해 **고유 상품 200개 예산을 지키는** 정책도 계산했다. MaxSim 앞부분을 먼저 확보하고, BM25 Top-100에서 중복 없는 상품을 순서대로 보충한다. 부족하면 MaxSim 후속 순위로 채운다.

| 후보 정책 | Candidate R@200 | 새 hit / 새 miss (vs. MaxSim 200) |
|---|---:|---:|
| MaxSim 200 | 92.65% | 기준 |
| MaxSim 190 + BM25 신규 10 | 93.30% | +16 / −3 |
| **MaxSim 180 + BM25 신규 20** | **93.50%** | **+24 / −7** |
| MaxSim 150 + BM25 신규 50 | 93.35% | +37 / −23 |

180+20의 paired 차이는 +0.85%p, 95% 구간 +0.30~+1.40%p다. 세 정책을 같은 validation에서 비교해 고른 탐색 결과이며, BM25 파라미터도 과거 labeled development에 영향을 받았다. 독립 검증 결과나 reranker의 최종 R@10으로 해석하지 않는다.

이 결과는 **후보 보완의 실용적인 대조군**이다. 새 파인튜닝의 순수 MaxSim 개선과 hybrid 후보 정책의 개선은 따로 보고한다. BM25로 gold를 찾았다는 이유로 validation 쿼리를 학습에 추가하거나 label-aware 후보 삽입을 하지 않는다.

### 3.4 입력 길이 증가는 첫 실험으로 권하지 않는다

정확히 같은 local tokenizer와 serializer로 측정했다. 길이는 special token 포함이다.

| Epoch 5 slice | 쿼리 수 | R@200 | Top-200 누락 수 |
|---|---:|---:|---:|
| Gold 상품 ≤384 tokens | 1,511 | 91.53% | 128 |
| Gold 상품 >384 tokens | 489 | 96.11% | 19 |
| 리뷰 5개 모두 ≤192 tokens | 1,372 | 91.25% | 120 |
| 리뷰 하나 이상 >192 tokens | 628 | 95.70% | 27 |

잘리는 입력의 실패율이 더 높다는 증거가 없다. 짧은 입력은 원래 정보가 적을 수 있고 카테고리 구성도 다르므로, 길이를 늘려도 소용없다는 인과적 결론은 아니다. 다만 **주요 후보 누락을 truncation 탓으로 보고 512 tokens부터 늘리는 우선순위는 낮다.**

Top-200 누락군의 gold 상품 원래 길이 중앙값은 188, Top-1 오답은 307 tokens이며, 68.03%에서 오답이 더 길다. MaxSim은 긴 상품에서 토큰별 최대값을 찾을 기회가 많아질 수 있다. 이는 상품 길이와 카테고리를 맞춘 train-only 진단을 해야 할 가설이며, 곧바로 길이 패널티를 넣을 근거는 아니다.

### 3.5 특정 영역의 약점은 있지만 전용 학습 가중치는 아직 이르다

Furniture는 219개 중 R@10 32.88%, R@200 80.37%, 누락 43개다. 전체 validation의 10.95%인데 전체 누락 147개의 29.25%를 차지한다. Kitchen & Dining은 1,148개에서 R@200 94.86%, 누락 59개다.

Furniture와 짧은 리뷰는 Stage 2의 필수 slice로 추적한다. Validation 실패를 보고 해당 카테고리만 즉시 oversample하면 과적합할 수 있으므로, 학습 query의 자체 full-catalog rank와 margin에서도 같은 문제가 나타나는지 먼저 확인한다. Leaf별 validation 표본은 작아 leaf별 승패를 근거로 설정을 조정하지 않는다.

## 4. Stage 2 공통 조건

비교군 모두 동일하게 적용한다. 아래 LR·예산·판정 기준은 **아직 실행하지 않은 실험 시작값**이다.

| 항목 | 설계 |
|---|---|
| 시작 checkpoint | Epoch 5의 `best.pt`; LoRA, token projection, 두 category head를 함께 로드 |
| 분할·입력 | 기존 train 18,000 / valid 2,000, seed-42 split, catalog 50,000, 동일 hashes |
| 표현·점수 | 공유 Contriever + LoRA r8/alpha16/query,value; 768→128 token projection; query 5×192, doc 384; token L2 normalization, review token mean MaxSim, Top-3 review mean 유지 |
| Loss | `CE(S/0.05, gold) + 0.1 L_query_path + 0.1 L_doc_path` 유지 |
| Negative 수 | Positive 1 + negative 7 유지; accumulation을 in-batch negative로 취급하지 않음 |
| 기본 구성 | Same-path 3, global 2, BM25 1, random 1 유지 |
| Optimizer | 새 AdamW, LoRA LR 1e-5, projection/head LR 1.5e-4, weight decay 0.01 |
| Schedule | 최대 2 epoch 기준 기존 형태의 선형 warmup/decay, warmup 10%; effective batch 32, 총 1,126 update |
| 메모리 | Microbatch 1 query, encode chunk 8, gradient checkpointing; 기존 FP32 조건으로 시작 |
| Validation | 0, 0.5, 1, 1.5, 2 epoch에서 full-catalog exact scoring; 신규 run마다 같은 평가 시점 |
| 선택 | 현재 파이프라인의 primary Candidate R@200, tie-break R@10; R@100·R@50·MRR@10 동시 보고 |
| 보존 | Stage 1 archive·config는 그대로; Stage 2에 별도 run, config, checkpoint, pool, logs |

LR은 완성된 표현을 보수적으로 이어서 조정하기 위해 기존 시작 LR의 절반으로 제안한다. 최적임을 검증한 값은 아니다. 이를 모든 대조군에 동일하게 적용하므로 mining 비교와 LR 효과를 섞지 않는다.

**기존 `--resume`로 설정을 바꾸는 형태가 아니다.** 기존 resume은 동일 config identity와 optimizer/scheduler 상태를 요구하고 8 epoch 일정이 끝났다. Stage 2는 가중치만 warm start하고 optimizer/scheduler를 새로 만든 별도 실험이다. 이후 Stage 2 자체를 중단·재개할 때는 optimizer/scheduler/scaler/RNG/progress를 모두 복원해야 한다. 이 warm-start 기능은 아직 구현하지 않았다.

Tensor·gradient 계약은 기존대로 유지한다. 개념적으로 query token `[B,5,Lq,128]`, candidate token `[B,8,Ld,128]`, review score `[B,8,5]`, 최종 score `[B,8]`, gold column 0이다. 실제 현재 코드는 query 1개씩 문서 chunk를 처리한다. Ranking은 projection과 공유 LoRA로, category loss는 해당 head와 공유 LoRA로 흐른다. Mining은 `eval/no_grad`, 저장 대상은 ID·rank·score·identity이며 학습 점수는 train mode에서 다시 계산한다.

## 5. 최소 비교 실험: 최신성과 탐색 범위를 분리

각 실험은 앞 실험의 학습 결과를 이어받지 않고, **모두 같은 epoch 5 가중치에서 독립적으로 시작**한다. Train query 순서, 샘플링 seed, update 수와 평가 시점을 맞춘다.

| ID | Negative pool | 유일한 주요 변경 | 확인할 질문 |
|---|---|---|---|
| **S0: continuation control** | 기존 epoch 4 pool 고정 | 공통 Stage 2 optimizer/schedule만 적용 | 낮은 LR로 더 학습하는 것 자체가 도움이 되나? |
| **S1: refresh within old sources** | 기존 frozen100 ∪ BM25100과 같은-path 전체를 epoch 5로 재채점, 2 epoch 고정 | S0 대비 pool의 채점 모델 최신화 | 오래된 hardness 순위가 병목인가? |
| **S2: full-catalog mining** | Epoch 5로 전체 catalog를 검색한 global pool + S1의 동일 same-path pool, 2 epoch 고정 | S1 대비 global 후보 탐색 범위 확대 | 기존 후보 집합 밖의 오답이 중요한가? |

S1/S2 모두 global 상위 20에서 2개, same-path 상위 10에서 3개를 뽑는 기존 규칙을 유지한다. S2는 전체 적격 상품 중 Top-200을 저장해 backup도 확보한다. BM25와 random 정책은 유지한다. Same-path 쿼터 외의 global/BM25에서도 같은 path가 나올 수 있으므로 실제 구성은 따로 기록한다.

필터는 검색 중 적용하거나 충분한 깊이에서 다시 채운다. Validation gold 2,000개, 해당 query의 gold, 중복 ID를 제외한다. 전체 카탈로그에서 query 자체의 gold를 포함한 rank는 train 진단용으로 계산할 수 있지만, negative pool에는 넣지 않는다. 카테고리 감독은 기존처럼 train gold 상품 라벨만 사용한다. 나머지 상품의 category를 validation 라벨이나 추측으로 채우지 않는다.

**실행 순서:** 먼저 공통 train probe를 채점하고 S1 pool을 만든다. S0/S1을 비교한 뒤 S2를 실행한다. 자원이 제한되면 핵심 변경 효과를 보는 최소 비교는 S0 대 S2지만, 이때 개선을 최신화와 검색 범위 중 하나로 특정하지 않는다.

S1이 S0보다 좋고 S2가 S1보다 더 좋으면 두 병목이 모두 지지된다. S1만 좋으면 전면 검색 비용을 정당화할 증거가 약하다. S2도 개선이 없으면 더 자주 mining하거나 negative 수부터 늘리기 전에 score/aggregation과 보조 loss를 점검한다.

### Mining 전에 남길 train-only 진단

고정 train query 1,024개를 category-stratified로 선택하고 별도 hash를 남긴다. 이 probe는 학습 데이터이므로 일반화 평가가 아니다.

- Epoch 5의 현재 global Top-20 중 기존 pool에 존재하는 비율, 같은-path Top-10의 교체율.
- 각 source의 `S(gold) − S(negative)` p10/p50/p90, negative-above-gold 비율, unique negative 수, 실제 same-path 비율, fallback 수.
- Train gold rank 구간별(≤10, 11–100, 101–200, >200) 성능과 category/길이별 분포.
- Raw ranking/query-CE/doc-CE와 가중 후 값, 공유 LoRA에 대한 각 loss의 gradient norm·cosine을 같은 소수 probe batch에서 측정. 값의 크기만으로 영향력을 판단하지 않는다.
- 높은 점수의 다른 ID는 자동으로 false negative라 부르지 않는다. 동일 텍스트·근접 중복 상품 수를 집계하고, 과제의 exact-ID 정답 정책을 유지한다. 근거 없이 soft label, positive relabel, score threshold 제외를 넣지 않는다.

## 6. 추가 실험은 결과에 따라 한 가지씩

### S3: 매 epoch 최신 pool로 교체

S2의 첫 epoch는 좋아지는데 두 번째에 margin 난이도가 급격히 낮아지고 R@200이 후퇴할 때 시행한다. S2와 같은 시작 가중치·초기 pool·schedule로 다시 시작하고, **Stage 2 epoch 1 끝에서만** 해당 모델로 global 및 same-path pool을 갱신한다. 첫 epoch 조건이 같으므로 두 번째 epoch의 갱신 효과를 분리할 수 있다. 고정 주기로 수행하며 validation 실패 query를 mining 입력으로 쓰지 않는다.

### S4: Top-200 경계에서의 다양한 경쟁 상품을 학습

현재 탈락의 32/37개가 기존 101–200위였다는 관측을 검증하는 실험이다. S2와 같은 pool·seed·초기 가중치에서 **global negative 2개를 뽑는 위치만** 바꾼다.

- 기존: 현재 global 1–20위에서 2개.
- 대안: 1–20위에서 1개 + 21–200위에서 1개.

나머지 same-path 3 / BM25 1 / random 1은 같다. 모든 negative가 최고난도에 집중되는 것을 완화하면서 검색 경계의 경쟁 상품을 보게 하는 가설이다. R@200 경계의 손실이 이 샘플링 탓이었다고 확정한 것은 아니다. 더 쉬운 negative 때문에 item discrimination이 나빠질 수 있어 R@10·R@100과 same-path margin을 함께 본다.

### S5: category CE의 Stage 2 기여도

현재 primary 실험에서는 query/doc CE 0.1을 유지한다. 같은 leaf 상품끼리는 category CE target이 같아 직접적인 item 구별 신호를 주지 않지만, 일반적인 표현·카테고리 경계에는 도움을 줄 수 있다.

최신 negative에서도 same-path 순위가 정체되거나 category gradient가 ranking gradient와 지속적으로 충돌할 때, 승자와 같은 고정 pool을 사용해 **둘 다 0.1 대 둘 다 0**을 비교한다. 두 branch를 함께 끄는 실험은 보조 목적 전체의 필요성을 본다. 좋아질 때만 query-only/doc-only 제거를 추가해 원인을 분리한다. Head 정확도가 올랐다는 이유만으로 retrieval 개선을 주장하지 않는다.

### S6: 리뷰 집계와 길이 편향 — 후순위

Train-only score 분석에서 gold의 Top-3 밖 리뷰 2개가 오답 구별에 도움이 되는지 먼저 본다. 필요하면 같은 checkpoint로 Top-3 대 Top-5 mean을 **full catalog**에서 비교하고, 유망한 집계만 동일 조건으로 학습한다. 저장된 Top-300 재정렬만으로는 새 scoring의 전체 recall을 평가할 수 없다. 리뷰별 score·선택 빈도는 이번 archive에 없어 현재 결론을 내리지 않았다.

상품 길이 문제는 same-path와 길이 구간을 맞춘 오답 margin을 먼저 확인한다. 확인 전에는 임의의 doc-length penalty, token filtering, IDF weight를 넣지 않는다. Query 길이 192→256과 doc 길이 384→512도 각각 독립된 후속 ablation으로 남긴다.

## 7. 성공 기준과 비용

첫 목표는 **pure MaxSim Candidate R@200을 epoch 5의 92.65%보다 개선하면서 기존 hit를 보존하는 것**이다. Hybrid 180+20의 93.50%는 추가 비용 대비 실용성을 비교할 대조선이며, pure-model checkpoint 선택과 섞지 않는다.

- 매 평가에서 R@10/50/100/200/300, MRR@10, new hits/new misses, rank bucket 이동을 기록한다. 기존 101–200위 106개, 짧은 리뷰, Furniture를 진단 slice로 고정해 추적한다. 이 validation ID들로 학습 샘플링을 조정하지 않는다.
- 승자 선택은 전체 validation R@200, 동률이면 R@10이다. 사전에 정한 실용적 승격 기준은 baseline 대비 +0.5%p(순증 10개) 이상을 제안한다. 이는 기대 성능이나 통계적 유의성의 기준이 아니다. 수치가 작거나 CI가 0을 포함하면 탐색 후보로 남긴다.
- 같은 예산의 S0와도 비교한다. R@200이 오르더라도 R@100·R@10의 손실을 명시하며, 최종 적용은 실제 reranker 전체-query R@10으로 확인한다. 후보에 gold가 없던 query도 실패로 포함한다.
- 모든 실험의 최대 예산은 2 epoch로 고정한다. 0.5 epoch 평가 두 번 연속 primary가 해당 run의 epoch-0 baseline보다 낮으면 중단하는 규칙을 비교군 전체에 적용할 수 있다. 이 경우 실제 사용 update 수를 보고하고 동일 길이 구간끼리도 비교한다. 임의로 승자만 오래 학습하지 않는다.
- 유망한 설정만 Stage 2 training seed 43/44로 대조군과 함께 반복한다. **Split seed 42와 저장된 split은 그대로 유지**하고 optimization/sampling seed만 바꾼다. 현재 단일 seed 설정을 그대로 바꾸면 split까지 바뀔 수 있으므로 향후 구현에서 분리해야 한다. 이는 같은 Stage 1 checkpoint에 조건부인 후속 학습 변동을 측정한다. 전체 pipeline의 seed 일반화는 Stage 1부터 다시 학습해야 한다.
- 기존 validation을 반복해서 사용했으므로 최종 성능은 development 결과로 부른다. 더 엄격한 독립 확인이 필요하면 새 split에서 Stage 1부터 다시 학습한다. 이미 학습에 사용한 query를 새 holdout으로 떼고 기존 checkpoint를 평가하는 방식은 독립 검증이 아니다.

Full train mining은 18,000×50,000 = **9억 query-product 점수**다. Validation의 2,000×50,000 = 1억 점수보다 scoring 부분이 약 9배 크다. Encoder 재사용·전송·토큰 길이 차이가 있어 실제 wall time을 9배로 단정하지 않는다. 전체 score matrix를 저장할 필요는 없고 기존 block scorer에서 Top-200과 필요한 gold rank를 유지하면 된다.

상품 토큰 FP16 cache는 기존 최대 약 4.58 GiB다. CPU catalog cache와 block transfer는 대안이지만 실제 TITAN Xp 12GB 전체 경로에서 메모리·시간을 측정해야 한다. 토큰 수와 negative 7개를 유지하는 초기 설계는 학습 peak를 크게 늘리지 않도록 한 선택이다. S3의 반복 full mining은 S2의 개선과 pool 노후화 증거가 나온 뒤에만 비용을 쓴다. 이 문서 작성 중 GPU 작업은 실행하지 않았다.

## 8. 권장 결론과 참고 근거

**우선 구현할 설계는 epoch 5 warm start + 같은 loss/Top-3/7 negatives + 최신 모델 기반 full-catalog hard-negative mining이다.** S0/S1/S2로 단순 추가 학습, 최신화, 검색 범위의 효과를 분리한다. 이후 필요할 때 S4의 global 난이도 분산과 S5의 category CE 제거를 각각 비교한다. S3의 반복 mining은 비용과 노후화 진단을 보고 추가한다. 입력 길이·모델 크기·LoRA 용량 확대는 이번 결과에서 최우선 근거가 없다.

현재 모델에서 고득점 오답을 채굴해 학습·추론의 negative 분포 차이를 줄이는 방향은 [ANCE 논문](https://arxiv.org/abs/2007.00808)과 개념적으로 맞는다. 여기서는 50,000개 catalog에 대한 exact MaxSim과 epoch 경계 갱신을 설계하므로, ANCE의 비동기 ANN 구현을 재현하는 것은 아니다.

[ColBERTv2 논문](https://arxiv.org/abs/2112.01488)은 late interaction에 denoised supervision을 결합한다. 이번 Stage 2에는 새 teacher나 distillation을 기본으로 넣지 않는다. 현재 실패의 원인이 label noise라는 증거가 없고, 프로젝트에서 teacher·miner의 전체 fine-tuning 이력도 따로 확인해야 하기 때문이다. 기존 Contriever와 BM25, 제공된 train data만으로 첫 실험을 닫을 수 있다.

기존 모델의 기반은 [공식 Contriever 저장소](https://github.com/facebookresearch/contriever)의 MS MARCO 체크포인트이며, 프로젝트의 mean-token MaxSim·리뷰 Top-3·category CE·LoRA 조합은 자체 방법이다. 논문의 baseline 재현 성능이라고 주장하지 않는다.

남아 있는 미확인 정보는 epoch별 train loss·실제 gradient 충돌·review-wise contribution·새 full-catalog train mining의 후보 교체율이다. 따라서 **후반 R@200 저하와 오류 분포는 관측 사실**, **pool 노후화·좁은 후보 탐색·category CE 간섭·길이 편향은 실험으로 구분할 가설**로 유지한다.
