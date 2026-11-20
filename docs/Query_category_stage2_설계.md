# Query category를 입력으로 사용하는 Stage-2 retrieval 학습 설계

작성일: 2026-11-10 KST.

상태: **Stage-2 retrieval 설계 제안**. Stage-2 학습은 아직 구현·실행하지 않았다.
선행 query 분류 실험은 별도 DeBERTa SSL 코드/Colab 패키지로 구현했다(전체 GPU 학습 전).

## 선행 과제: query category labeling 검증

Stage-2에 앞서 **리뷰 다섯 개를 입력으로 category path를 예측하는 전용 분류기**의 성능부터 확인한다.
기존 retrieval 보조 head의 전체 경로 정확도 41.5%는 이 전용 분류기의 학습 결과가 아니다.
사용자 선택에 따라 E5가 아닌 **DeBERTa-v3-large query 전용 계층 분류기**를 사용한다.
기존 상품 분류의 세 loss 비교를 반복하지 않고 18,000 train / 2,000 validation으로 정확도 확보를 우선한다.
먼저 supervised로 초기 teacher를 학습하고, 라벨 없는 test query 19,858개에 pseudo-labeling/consistency SSL을 적용한다.
실행 노트북은 `notebooks/12_query_category_deberta_ssl_colab.ipynb`, 사용법은 `docs/Query_category_SSL_Colab.md`다.
전체 경로 및 깊이별 accuracy, 고정 precision에서의 coverage를 평가한다.
새 18k/2k 분할은 기존 retrieval split과 다르므로, 이후 retrieval 평가에서는 teacher의 라벨 노출 범위를 다시 확인한다.
Query SSL의 미라벨 입력은 리뷰 query이며, 미라벨 catalog 상품과 구분한다.

2026-11-10 확인 범위에서 query 분류 전용 E5 SSL 노트북은 발견하지 못했다.
프로젝트·runs/dist·Downloads의 관련 파일과 Google Drive의 `Colab Notebooks` 폴더 88개 항목을 확인했다.
Drive에서 찾은 `07_category_lora_colab.ipynb`와 로컬 동명 노트북은 상품 title/features 입력의 지도학습이다.
당시 확인한 상품용 DeBERTa 지도학습 실험은 query SSL 전환 후 삭제했다.
`06_e5_large_lora.ipynb`는 리뷰 검색+category 보조 학습, `11_query_category_dense_colab.ipynb`는 동결 검색 진단이다.
다른 Drive 폴더나 별도 저장 위치에 노트북이 없다고 단정하는 확인은 아니다.

## 목표

Category path labeling의 목적은 독립적인 분류 성능이 아니라 dense retriever 보강이다.
현재 retrieval LoRA를 초기값으로 사용하여 query에 category prefix를 붙인 입력으로 추가 학습한다.
새 단계에서는 category auxiliary loss를 끄고 retrieval ranking loss만 사용한다.
현재 모델로 찾은 hard negatives를 사용하여 category 공통 의미와 개별 상품 구별을 함께 학습하도록 한다.

기존 진단은 encoder를 동결하고 추론 입력만 바꿨다. 따라서 **보강된 입력으로 모델을 다시 학습하는 가설은 아직 검증하지 않았다.**
동결 진단의 음성 결과로 이 추가 학습의 가치나 category labeling 실험의 우선순위를 판단하지 않는다.

## 현재 확인한 코드·설정

- 초기 checkpoint: `runs/lora_e5_large_category_warm_full_05/adapter/`.
- 기존 목적함수: `ranking loss + 0.1 * review category auxiliary loss`.
- 기존 학습 split: train 14,400 / valid 1,600 / outer 4,000.
- 기존 negatives: dense 3개 + BM25 3개 + random 1개, 정답을 포함해 query당 8개 후보.
- Dense mining reference는 원본 E5의 `runs/dense_e5_large_20261105_full`이며 pool depth는 100이다.
- 현재 sampler는 pool에서 무작위 선택한다. 최신 retrieval LoRA 점수에 따른 지속적 재마이닝은 아니다.
- `category.enabled=false`로 보조 head/loss를 끄는 경로는 이미 있다.
- 현재 `scripts/lora.py`에는 기존 retrieval adapter를 새 단계의 초기값으로 불러오는 별도 옵션이 없다.
  `--category-head-init-dir`는 분류 head 초기화용이며 이 목적의 encoder warm start가 아니다.
- 기존 run의 `--resume`은 설정·모델·optimizer·scheduler·진행 상태를 동일하게 복원한다.
  objective와 입력을 변경하는 새 단계에 그 checkpoint를 그대로 resume하는 방식은 맞지 않는다.

## 최소 비교

| 조건 | 초기 adapter | Stage-2 입력 | 추가 loss | Negative pool | 역할 |
|---|---|---|---|---|---|
| A | 기존 adapter | 원본 리뷰 | 학습 없음 | 해당 없음 | 현재 기준 |
| B | 동일 adapter | 원본 리뷰 | retrieval only | 갱신한 공통 pool | 추가 학습·negative 갱신 대조군 |
| C | 동일 adapter | 리뷰 + 정답 category | retrieval only | B와 동일 | category-conditioned 학습의 oracle 진단 |
| D | 동일 adapter | 리뷰 + 예측 category | retrieval only | B와 동일 | 실제 적용 가능한 실험 |

핵심은 B와 C/D의 비교다. A와 D의 차이만으로는 추가 epoch, 새 negative pool, category loss 제거,
category 입력의 기여를 분리할 수 없다. C의 validation/outer 정답 category는 진단용 입력이며 실제 배포 성능이 아니다.

모든 Stage-2 조건은 seed, update 수, optimizer/scheduler, batch, learning rate, negative ID 샘플링을 맞춘다.
첫 비교에서는 입력 보강 외의 변경을 최소화한다. 학습 집계는 기존 Top-2를 우선 유지하고,
동일한 모델에 대해 실제 사용하는 Top-3 검색 평가를 별도 기록한다.
Top-3 학습으로 변경하려면 B/C/D 모두 같은 설정으로 변경하고 기존 학습과의 차이를 명시한다.
선택 지표는 최종 목표인 validation R@10을 중심으로 하고 R@100/200도 함께 기록한다.

## Category 입력과 label 정책

리뷰 5개를 각각 인코딩하는 구조를 유지한다. 다섯 리뷰를 하나의 512토큰 입력으로 합쳐 비교하지 않는다.
Category prefix는 각 리뷰에 동일한 template으로 붙이며 train/eval에서 같은 규칙을 사용한다.
상위 2단계 prefix와 전체 경로는 config로 분리한다. 기존 보조 head의 전체 경로 정확도가 낮으므로 둘을 같은 조건으로 취급하지 않는다.

D에서는 train과 validation/outer 모두 예측 경로를 사용하는 것이 원칙이다.
Train에만 정답 경로를 사용하고 평가에서 예측으로 바꾸면 label 품질 차이가 추가된다.
이는 별도 실험으로 구분해야 하며 oracle C와 실제 D를 혼동하지 않는다.

Train 예측은 가능한 경우 OOF 방식으로 만든다. OOF를 주장하려면 category predictor의 encoder/head 학습까지 해당 query 라벨을 배제했는지 확인한다.
분류 head만 fold에서 제외하고 encoder가 이미 그 라벨로 학습된 경우 완전한 OOF라고 부르지 않는다.
기존 teacher의 in-sample train 예측을 쓰는 작은 pilot은 가능하지만, train/eval prediction 품질 차이를 제한점으로 남긴다.

Category predictor는 별도 고정 teacher로 유지하거나 경로 예측을 미리 cache한다.
새 retrieval 학습으로 바뀐 encoder 표현에 기존 head를 그대로 연결해 매번 예측하는 것은 다른 online 공동학습 실험이다.
이번 기본 설계에는 포함하지 않는다.

Confidence gating 또는 category dropout은 명시적 선택 옵션이다. 기본 실험에 임의로 추가하지 않으며,
도입 시 train/eval 동작과 비교군을 기록한다. Category auxiliary loss를 끈다고 기존 adapter가 학습했던 category 정보를 지우는 것은 아니다.

## Hard negative 갱신

기존 최선 adapter로 **학습 query만** 전체 카탈로그에서 다시 검색하여 높은 점수의 오답 후보를 모은다.
Gold item ID와 중복 후보를 제거한다. 초기 비교는 동일한 pool과 동일한 negative 샘플 ID를 B/C/D에 사용한다.
BM25/random negative 혼합 비율은 기존 config를 기준으로 통제하며 임의로 동시에 변경하지 않는다.

Category 단어만 맞는 다른 상품도 점수가 높다면 negative 후보로 남아야 한다.
그래야 단순히 범주만 맞추는 shortcut으로 retrieval loss를 해결하기 어렵다.
이를 위해 미라벨 상품이나 validation/outer 상품에 정답 category를 붙여 mining에 사용하지 않는다.
Negative 선택은 우선 검색 점수와 학습 query의 gold ID를 기준으로 한다.

추가 갱신이나 조건별 mining은 다음 단계의 별도 비교다. 처음부터 서로 다른 mining 결과로 B/C/D를 비교하면 입력 보강의 효과가 섞인다.

## Warm start와 평가

새 run ID에서 **adapter 가중치만** 초기화하고 새 optimizer/scheduler를 만든다.
기존 category head는 Stage-2 retrieval 모델에서 제외한다. 원래 checkpoint/adapter와 baseline 파일은 수정하지 않는다.

기존 adapter는 14,400/1,600/4,000 split으로 학습되었고 새 query teacher는 사용자가 선택한 18k/2k로 학습한다.
따라서 기존 4k를 그대로 쓰면 teacher가 일부 라벨을 이미 학습했고, 새 2k를 쓰면 adapter가 일부 정답을 이미 학습했을 수 있다.
어느 쪽도 자동으로 독립 retrieval holdout이 되지 않는다. 후속 retrieval 평가에서는 두 모델의 학습 query를 함께 확인하고,
필요한 경우 fold별 재학습/OOF 등으로 평가를 설계한다. 현재 2k 분류 점수는 개발 성능으로 보고한다.

공유 encoder/adapter를 업데이트하므로 Stage-2 평가에서는 상품 벡터도 새 모델로 다시 인코딩한다.
기존 상품 cache는 초기 mining이나 동결 A에는 사용할 수 있지만, 업데이트한 query encoder와 섞어 새 모델 성능을 측정하지 않는다.

## 구현 시 필요한 작업

1. 기존 adapter의 provenance를 검증하여 새 단계에서 초기화하는 경로.
2. 원본/정답/예측 prefix를 구분하는 query input config 및 train/eval 일관성.
3. 학습 query용 갱신 negative pool과 독립 manifest/run artifact.
4. Category loss 제거 시 parameter/optimizer group과 checkpoint 이름 정합성.
5. 같은 조건의 B/C/D와 평가 시 상품 재인코딩.
6. Tiny model에서 forward/backward, ranking loss의 LoRA gradient, finite 값, checkpoint 재개 검증.

이 항목들은 구현 요구사항이며 현재 모두 구현됐다는 체크리스트가 아니다.

## 참고

현재 모델에 맞춘 negative를 갱신하는 학습 방향: [ANCE](https://arxiv.org/abs/2007.00808).
생성형 확장 연구에서도 동결 retriever에서의 성능 저하와 결합 방식의 효과는 구분된다:
[Query Expansion Is More Than Generation](https://arxiv.org/abs/2608.25521).
두 연구가 이 프로젝트의 category-conditioned Stage-2 성능 향상을 보장하지는 않는다.
