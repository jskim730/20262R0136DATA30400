# AWS에서 ModernBERT로 리뷰–상품 재정렬 학습

> 개발 당시 기록이다. 본문의 명령과 `src/`·`scripts/` 경로는 정리 전 구조(commit `5d73d4f`) 기준이며, 현재 실행 방법은 [최종 제출 재현 안내](R2_FULL_재현.md)를 따른다.

2026-11-19 · 실험 설계와 [AWS 실행 절차](ModernBERT_AWS_실행.md)

**Contriever Stage 1 epoch 5와 BM25의 RRF Top-100으로 ModernBERT를 검증하고, 기존 LambdaMART를 넘어서는지 확인한다.** 학습 후보는 전체 카탈로그에서 다시 만들고, ModernBERT 단독 점수와 검색 점수 결합, LambdaMART에 ModernBERT logit을 추가한 모델을 비교한다. 같은 ModernBERT 체크포인트에서 Top-200의 추가 효과를 측정한다.

## 1. 기준 성능과 개선 여지

개발 쿼리 2,000개와 상품 50,000개에서 정답 후보 포함률을 구했다. 저장된 Contriever와 BM25의 Top-500 순위를 기존 가중치 0.8/0.2, 상수 20으로 다시 결합해 Top-200을 계산했다. 재계산한 모든 쿼리의 상위 100개는 기존 검증 후보와 상품 및 순서가 일치했다. [후보 설정](../configs/contriever_hybrid.json) · [검증 산출물](../runs/contriever_hybrid_validation_20261117/summary.json)

| 기존 RRF에서 정답이 있는 범위 | 쿼리 수 | 전체 쿼리 대비 비율 |
|---|---:|---:|
| Top-10 | 1,130 | 56.50% |
| Top-30 | 1,459 | 72.95% |
| Top-50 | 1,614 | 80.70% |
| Top-100 | 1,789 | 89.45% |
| Top-150 | 1,839 | 91.95% |
| Top-200 | 1,876 | 93.80% |

후보 포함률은 이 개발셋에서 완벽하게 재정렬했을 때 가능한 Recall@10의 상한과 같다. 예를 들어 전체 Recall@10이 70%에 도달하려면 후보에 정답이 들어온 쿼리 중 Top-30에서는 **96.0%**, Top-100에서는 **78.3%**, Top-200에서는 **74.6%**의 정답을 10위 안에 올려야 한다. Top-30에서 Top-100으로 늘리면 정답 330개가 추가되고, Top-100에서 Top-200으로 늘리면 87개가 더 추가된다. 후보가 늘면 모델이 구분해야 할 오답도 늘어나므로 실제 성능은 동일 쿼리에서 비교한다.

기존 LambdaMART의 개발 2,000개 5-fold OOF Recall@10은 **62.30%**, RRF는 **56.50%**다. 사용자가 보고한 Kaggle Recall@10은 LambdaMART **0.63379**, RRF **0.58193**, 같은 RRF Top-30 후보의 zero-shot ModernBERT **0.32218**이다. 제출 후보를 고를 때는 이번 확인용 쿼리에서 다시 학습한 LambdaMART와 쿼리 단위로 비교한다. [기존 OOF 비교](../runs/contriever_hybrid_validation_20261117/comparison.md) · [Zero-shot 기록](../reports/reranker_zero_shot_kaggle_20261119.json) · [Hybrid 기록](../reports/contriever_hybrid_kaggle_20261119.json)

같은 개발 쿼리의 저장 순위에서 LTR Top-30 항목의 **95.92%**가 RRF Top-100에 포함됐다. `RRF100 ∪ LTR100`은 쿼리당 평균 **122.263개**, 후보 Recall **91.90%**였다. 이 값은 기존 LambdaMART의 OOF 후보로 측정했으며 합집합의 실제 Recall@10은 별도로 평가한다. [저장 후보와 해시](../runs/contriever_hybrid_signals_20261117/summary.json)

## 2. 학습용 입력과 후보

- **초기 가중치**는 기존 zero-shot에 사용한 `tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss`, revision `4590c949adf44d33abcc5e899f7771e1099db27c`로 고정한다. 공개 모델 카드는 MS MARCO labeled-list와 LambdaLoss를 명시한다. 이 체크포인트의 과제 적격성은 공개 이력에 근거한 프로젝트 검토다. 교수님의 개별 승인 기록은 Contriever 등 별도 체크포인트에 해당한다. [모델 카드](https://huggingface.co/tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss) · [프로젝트 적격성 검토](../reports/reranker_candidates_20261118.md)
- **입력**은 `data/processed/contriever`의 리뷰 5개를 원래 순서로 빈 줄로 이어 붙인 query와, title·store·features·description 중 값이 있는 필드를 연결한 상품이다. 기존 tokenizer의 pair 입력, `longest_first`, 특수 토큰 포함 최대 1,536을 유지한다. 기존 테스트 추론에서 595,740쌍 중 40,852쌍(6.86%)이 이 한도를 넘었다. 학습·개발에서는 정답/오답별 잘림률을 다시 기록한다. 모델 입력은 추론 시에도 제공되는 필드로 구성한다. [입력 구성](../src/review_matching/encoder_data.py) · [기존 채점 코드](../src/review_matching/reranker_zero_shot.py) · [추론 기록](../runs/reranker_kaggle_test_exports/summary.json)
- **분할**은 Contriever 체크포인트에 고정된 학습 18,000개와 개발 2,000개를 따른다. 개발 2,000개는 이전에도 모델 선택에 쓰였다. 이번 선택에 따른 편향을 줄이기 위해 실행 전에 개발 query ID를 seed 42로 고정 분할해 1,000개는 epoch·결합 방식 선택, 나머지 1,000개는 선택 후 한 번 비교하는 데 쓴다. 두 목록의 ID와 해시를 저장한다. 과거 개발 2,000개 지표는 해당 실험의 참고값으로 기록한다. [Stage 1 분할 설정](../configs/contriever_maxsim_server.json)
- **학습 후보 재생성.** 기존 Stage 2 mining은 개발 정답 상품 2,000개를 오답 풀에서 제외했다. 이 비대칭 때문에 개발 성능이 낙관적으로 나올 수 있다. 전체 카탈로그 BM25의 기존 Top-100 캐시를 대조한 결과, 개발 정답 상품의 96.60%와 그 외 상품의 96.40%가 학습 쿼리의 Top-100에 한 번 이상 등장했다. 개발 상품도 자연스럽게 경쟁 후보에 들어오도록 아래 절차로 학습 후보를 새로 만든다. [기존 후보 필터](../src/review_matching/contriever_maxsim_data.py#L79) · [BM25 입력 설정](../configs/contriever_maxsim_server.json)
- **검색 규약.** 기존 학습 쿼리 18,000개를 Stage 1 epoch 5 MaxSim과 BM25로 전체 50,000개 상품에서 각각 Top-501까지 검색한다. 각 학습 쿼리의 자기 정답만 제거해 소스별 Top-500을 구성한 뒤 RRF(`c=20`, dense 0.8, BM25 0.2)로 합친다. 소스 순위·선택한 체크포인트·BM25 설정·카탈로그/쿼리 순서·split 해시를 기록한다. 앞선 Top-100 BM25 캐시는 재마이닝 깊이를 충족하지 않는다. 개발·테스트에서는 정답 삽입과 라벨 기반 후보 필터 없이 원래 검색 결과를 사용한다. [MaxSim 검색](../src/review_matching/contriever_submission.py#L197) · [RRF 후보 생성](../src/review_matching/contriever_hybrid.py#L25)
- **첫 학습 그룹.** 기본 `train_group_size=8`은 정답 1개, 1–10위 오답 3개, 11–30위 2개, 31–100위 1개, 101–200위 1개다. 마지막 구간에 유효 후보가 부족하면 201–500위를 사용한다. 31–100위 오답 두 개와 깊은 오답을 모두 유지하는 구성은 `train_group_size=9`인 비교안이다. `train_group_size=4`는 처리량 대조에 쓴다. 구간별 quota를 config에 두고 합이 그룹 크기와 맞는지 검사한다. seed·epoch·query ID로 샘플과 그룹 내 정답 위치를 재현한다. 유효한 고유 오답만 비복원 추출한다.

## 3. AWS 단일 L4 학습 설정

수업 프로젝트에 기록된 SageMaker `ml.g6.2xlarge`, L4 24GB 한 장, 디스크 50GB를 계획 기준으로 삼는다. 실제 가용 VRAM과 여유 디스크는 실행 시 확인한다. [프로젝트 AWS 환경](AWS_작업_시작하기.md) · [AWS G6 사양](https://aws.amazon.com/ec2/instance-types/g6/)

| 항목 | 첫 실행 제안 |
|---|---|
| 학습 대상 | ModernBERT 전체 인코더와 기존 scalar score head |
| 손실 | 쿼리별 후보 `G`개의 raw logit에 sampled softmax cross-entropy, 온도 1 |
| Optimizer | AdamW, LR `1e-5`, weight decay `0.01`, 전체 update의 5% linear warmup 후 linear decay |
| 배치 | optimizer update당 16 queries 고정. VRAM과 처리량을 보고 microbatch 4 또는 8 queries를 우선 검증. 필요 시 1 또는 2 queries 사용 |
| 정밀도·메모리 | FP32 학습 파라미터, BF16 autocast, FP32 loss, dynamic padding. 긴 그룹에서 메모리가 부족하면 gradient checkpointing을 먼저 적용 |
| 학습량 | seed 42, 최대 2 epochs. 그룹 8은 epoch당 144,000 pairs, 1,125 updates. 기본 평가는 epoch 1·2 비교 |

리뷰 묶음과 후보 상품을 한 쌍씩 결합해 `input_ids, attention_mask [B×G,L]`을 만든다. 모델 출력 `logits [B×G,1]`을 `[B,G]`로 바꾸고 `cross_entropy(logits.float(), gold_index)`를 계산한다. `gold_index`는 `int64 [B]`다. microbatch를 4/8 query로 올리면 gradient accumulation을 4/2회로 맞춘다. 쿼리별 loss를 16개 단위로 같은 가중치로 평균한다. Dropout과 수치 연산 순서에 따라 세부 결과는 달라질 수 있다. 초기 LambdaLoss 모델에서 sampled CE로 프로젝트 정답을 학습한다. 평가에서는 기존 `score_block`처럼 pair를 길이별로 배치해 패딩을 줄이고 점수를 원래 후보 순서로 되돌린다. [기존 채점 배치](../src/review_matching/reranker_zero_shot.py#L86)

## 4. 실행 순서와 선택 기준

1. **입력 및 후보 준비.** 원본과 processed manifest, catalog/query 순서, split, 초기 모델 revision을 확인한다. 소규모 학습 쿼리에서 새 mining을 먼저 점검하고, 학습 18,000개의 후보를 별도 경로에 저장한다. 자기 정답 제거와 고유성, 개발 상품이 다른 상품처럼 경쟁 후보에 등장하는지, 101–200위 오답 생성 여부를 검사한다. 개발 RRF Top-200은 저장된 소스 순위로 계산한다.
2. **재현성과 처리량 측정.** 동일 pair의 기존 FP32 scorer와 새 epoch 0 경로를 대조한다. 기존 scorer를 L4에서 재현하고, TITAN Xp의 참조 logit을 확보하면 같은 pair에 대해 교차 GPU 차이도 기록한다. 최대 절대 오차와 평균 Top-10 집합 일치율을 보고한다. FP32 smoke의 시작 허용치는 최대 오차 `0.01`과 평균 Top-10 집합 일치율 `99%`로 두고, 임계 부근 동점과 backend를 확인한다. BF16 채점의 순위 차이와 처리량은 별도로 측정한다. 대표 길이와 긴 pair를 포함해 그룹 4·8에서 가능한 microbatch 4·8을 시험하고, VRAM에 맞춰 줄인다. 워밍업 후 학습 50 updates와 실제 쿼리 200개 × 후보 100개의 처리량을 각각 재고, 유한 loss와 인코더·head gradient, optimizer step, 재개 후 점수를 확인한다. 본학습은 초기 체크포인트에서 시작한다. [기존 scorer의 장치별 설정](../src/review_matching/reranker_zero_shot.py#L105)
3. **체크포인트 및 점수 결합 선택.** 선택용 1,000개의 RRF Top-100에서 epoch 1·2의 raw logit을 저장한다. 프로젝트 학습 전 모델 점수는 `--epoch-zero`로 추가할 수 있다. RRF, ModernBERT 단독, 선형 순위 평균, 역순위 결합, 표준화된 점수 결합, **LambdaMART OOF**, **LambdaMART+CE OOF**를 같은 쿼리에서 비교한다. 순위 결합은 기존 선형 평균과 `(1−λ)/(20+r_RRF)+λ/(20+r_CE)`를 비교한다. 점수 결합은 `(1−λ)·z(s_RRF)+λ·z(logit_CE)`로 쿼리 안에서 표준화하고, 분산이 0인 채널은 0으로 둔다. `s_RRF`는 소스 순위로 계산한 가중 RRF 원점수다. `λ∈{0,0.25,0.5,0.75,1}`에서 선택한다. 개발 Recall@10을 우선하고 MRR@10으로 동률을 푼다. 후보 깊이 비교에는 epoch 1·2 중 선택된 학습 체크포인트를 사용한다.
4. **후보 깊이 선택.** 같은 체크포인트로 RRF 101–200위만 추가 채점하고 저장 점수와 합쳐 Top-50·100·200을 비교한다. Top-30은 기존 결과와 연결해 보고한다. 깊이별로 순위와 쿼리 내 표준화를 다시 계산하고, 같은 결합 설정에서도 깊이별 차이를 측정한다. 선택용 쿼리에서 실제 성능과 테스트 예상 채점 시간을 기준으로 깊이를 정한다. 같은 Recall@10이면 더 적은 후보를 선택한다. `RRF100 ∪ LTR100`은 별도 확장 조건이다. 선택용 CV에서 합집합용 LTR 순위는 평가 fold를 제외한 모델로 얻는다. 합집합 위에서 추가 학습하는 모델을 평가할 때는 각 fold의 학습 쪽 후보도 내부 OOF로 생성한다. 이 조건을 최종 선택하면 선택용 1,000개의 OOF 합집합으로 새 LTR을 학습하고, 확인용 합집합은 선택용 1,000개에서 적합한 기존 LTR로 생성한다. 이미 채점한 RRF100과 겹치는 쌍의 logit은 재사용한다.
5. **최종 확인.** 선택용 1,000개에서 설정을 고정하고 남겨 둔 1,000개에 한 번 적용한다. 두 LambdaMART 모델을 선택용 1,000개만으로 각각 학습하고 확인용 데이터에 적용한다. 기존 전체 LTR 후보로 순위를 만든 LambdaMART를 제출 기준으로 삼고, 동일 후보에서 기존 16개 특성만 쓰는 대조군도 둔다. Recall@10·MRR@10, 후보 누락, 정답이 Top-10에 새로 든 수와 밀려난 수, query 단위 paired bootstrap 95% 구간을 보고한다. 후보 밖 정답은 전체 지표에서 0으로 계산한다. 확인용 Recall@10이 기존 LambdaMART보다 높을 때 제출 후보로 검토한다. [기존 LambdaMART 평가](../runs/contriever_hybrid_validation_20261117/comparison.md)
6. **실행 시간 산정.** 그룹 8에서 2 epochs 학습은 288,000 pairs와 2,250 updates다. 테스트 19,858개에 대해 Top-100은 1,985,800 pairs, Top-200은 3,971,600 pairs다. 기본 개발 채점량은 각각 400,000·500,000 pairs다. 학습 40 pairs/s, 채점 100 pairs/s라는 예시 가정에서 개발 채점까지 포함하면 각각 약 8.6시간과 14.4시간이다. 새 학습 후보 검색, LTR 소스·특성 생성, 합집합 추가 채점 시간은 별도다. 50,000개 상품 인코딩과 소규모 query 검색의 소요 시간을 따로 기록해 재마이닝 비용을 추산한다. 본학습 체크포인트는 optimizer update 경계에서 모델·optimizer·scheduler·RNG·epoch·다음 batch 위치를 저장한다.

## 5. LambdaMART 특성 및 테스트 저장 규약

- **기존 특성 + logit.** 기존 16개 LambdaMART 특성은 세 MaxSim 체크포인트와 BM25의 순위·점수·정규화 점수 및 등장 횟수다. 테스트의 `predict_lambda`에 기존 Top-10 경로와 함께 가변 Top-K 및 지정 후보의 특성·점수 내보내기를 추가하도록 설계한다. `(query_id, item_id)`로 후보별 행을 정렬한 뒤 ModernBERT raw logit 한 열을 붙인다. 기존 LTR 소스에 없는 RRF 후보도 포함하고, 그 소스의 rank 0·raw score NaN·정규화 점수 0 규약을 일관되게 적용한다. 등장 횟수는 기존 소스 순위와 참조 쿼리 수에서 계산한다. 특성 열 순서·모델 버전·후보 해시를 저장한다. [특성 코드](../src/review_matching/contriever_hybrid_evaluation.py#L74) · [테스트 채점 코드](../src/review_matching/contriever_hybrid_kaggle.py#L151)
- **동일 fold, 동일 비교 조건.** 선택용 1,000개에서 쿼리 단위 5-fold를 고정하고 동일 학습 설정으로 16개 특성과 17개 특성을 비교한다. 학습 fold의 후보에 정답이 있는 그룹으로 LambdaMART를 적합하고, 평가에서는 모든 쿼리를 센다. 기존 16개 특성으로 전체 LTR 후보를 순위화한 결과는 별도로 기록해 제출 기준을 보존한다. 확인용 쿼리의 라벨은 4절의 최종 확인 단계에서만 지표 계산에 쓴다. 기존 개발 2,000개 OOF 및 그 전체를 사용한 테스트 가중치는 이 확인 절차의 비교 모델을 대체할 수 없다.
- **원시 점수 보존.** 검증된 후보 순서대로 테스트 logit을 FP32 `[19_858,K]`에 저장한다. 후보 item ID 매핑, query 순서, checkpoint/tokenizer/입력 해시, 완료 행, 후보별 RRF·LTR 점수와 feature artifact를 함께 기록한다. 합집합처럼 행마다 K가 다르면 item·score 벡터와 row offsets를 저장한다. 블록 완료 시 재개 상태를 저장하고, 완성 후 CSV의 행 순서와 행마다 고유한 상품 10개를 확인한다. RRF Top-200 테스트 후보는 같은 Top-500 소스 캐시에서 넓히고 기존 Top-100과의 prefix 일치 여부를 확인한다. [테스트 후보 생성기](../src/review_matching/contriever_hybrid.py)
- **저장 점수 활용.** 열 정규화의 temperature와 강도는 CE logit 척도로 선택용 개발 데이터에서 다시 고른다. 새 후보를 추가하는 리뷰 기억이나 LTR 합집합 실험에서는 저장 점수와 겹치는 쌍을 재사용하고 추가된 후보만 채점한다.

## 6. 설계 단계에서 확인한 범위

기존 검증에서 원본 7개와 Contriever processed 입력·개발 후보의 해시를 확인했다. 고정 BM25 학습 캐시와 RRF/LTR 개발 후보 파일의 해시·행 순서를 대조하고, 개발 상품의 BM25 등장률과 LTR Top-30 겹침, 후보 합집합의 크기와 Recall을 다시 계산했다. [AWS 실행 절차](ModernBERT_AWS_실행.md)에서 각 단계의 구현 진입점을 확인할 수 있다. 전체 카탈로그 마이닝과 L4 처리량은 실제 AWS 실행에서 확인한다.
