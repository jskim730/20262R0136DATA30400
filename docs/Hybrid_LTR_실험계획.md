# 현재 임베딩에서 hybrid / LTR / encoder 변경을 결정하는 실험

기준일: 2026-11-04. 현재 문서는 실험 설계와 기준선 선택 기록이다.
이 문서의 설계를 바탕으로 hybrid 후보 생성과 LambdaMART/MLP head 학습을 구현했다.
현재 실행 범위와 AWS 절차는 [LTR 실험·AWS 실행](LTR_실험과_AWS_실행.md)을 따른다.
실제 일부 query의 CPU smoke에 이어 LambdaMART 전체 20,000-query CPU OOF 평가를 완료했다.
결과는 [로컬 LambdaMART 검증](../reports/lambdamart_cpu_20261104.md)에 기록했다.
MLP의 전체 GPU/OOF 실험과 새 encoder 학습은 미실행이다.

## 확정한 기준선과 현재 권고

- 사용자 결정: 기존 E5 Top-2 제출의 Kaggle Recall@10 **0.49561**을
  **zero-shot dense 기준선**으로 사용한다. E5 가중치는 학습하지 않았지만,
  Top-2 결합 방식은 개발 라벨로 비교·선택했으므로 완전히 untuned인 설정은 아니다.
- Top-3 CSV와 로컬 결과는 보존하되 추가 제출은 진행하지 않는다.
- 다음 우선순위는 **현재 임베딩 고정 → 비학습 hybrid → frozen-feature LTR 비교**다.
  큰 모델이나 전처리 변경은 별도 축에서 판단한다. 여러 변경을 동시에 넣지 않는다.
- LTR을 실험하는 것과 최종 검색기에 채택하는 것은 별개다. 개선이 검증된 경우 채택한다.

과제 원문 `reference/final_project.pdf` p.6 및 tutorial p.12에는 BM25, dense retrieval,
**fine-tuning with learning-to-rank**의 결과 비교가 필수라고 명시되어 있다.
본 지침은 세 접근법의 Kaggle Recall@10 보고도 요구하지만 최종 해법에 모두 포함할 필요는 없다.
새 LambdaMART ranker를 학습하는 것만으로 encoder fine-tuning을 수행했다고 부르지 않는다.
Frozen ranker 실험은 우선 의사결정용이며, 별도의 명시적인 ranking fine-tuning 비교도 계획한다.

## 현재 증거와 해석 범위

전체 20,000개는 기존 방법 선택에 사용한 개발 데이터다. 아래 값은 독립 holdout 성능이 아니다.

| 기존 / 계산한 진단 | 값 | 의미 |
|---|---:|---|
| E5 Top-2 R@10 | 47.495% | 현재 단독 dense 순위 품질 |
| E5 Top-2 R@1000 | 97.675% | 후보 안 정답 포함률; 최종 성능 보장 아님 |
| Dense top-100 ∪ BM25 top-100 | 89.075% | 평균 후보 164.90개에서 정답 포함률 |
| Dense top-500 ∪ BM25 top-100 | 96.255% | 평균 후보 538.83개에서 정답 포함률 |
| Dense top-1000 ∪ BM25 top-100 | 97.985% | 평균 후보 1,031.82개에서 정답 포함률 |
| Dense만 top-10 적중 / BM25만 적중 | 3,646 / 2,029개 | 결합을 시험할 보완성이 존재 |
| 현재 Top-2 실패 중 리뷰·정답 상품 모두 안 잘림 | 86.144% | 직접적인 두 입력의 잘림만으로 실패 대부분을 설명하기 어려움 |
| 개별 리뷰가 하나라도 잘린 쿼리 | 4.915% | 쿼리 chunk 처리 대상의 범위 |
| 통합 문자열이 잘릴 쿼리 | 31.515% | 단순 concat을 기본값으로 바꿀 근거 부족 |

합집합 Recall은 정답을 아는 이상적 reranker의 상한이다. 현재 임베딩/feature로 그 상한을
달성할 수 있다는 뜻은 아니다. 특히 R@1000이 높아도 미세한 상품 차이를 구분하는
표현력이나 일반화가 충분하다고 단정할 수 없다. Top-2/Top-3 차이가 작다는 것도
**두 점수 결합 규칙의 차이**만 설명하며 encoder 표현력 한계를 측정한 결과가 아니다.

후보 진단의 원본 수치·입력 해시는 `reports/hybrid_candidate_diagnostics_20261104.json`에 있다.
기존 BM25 저장 깊이는 100이므로 BM25@500/@1000 또는 같은 깊이의 대칭 결합 결과는 미측정이다.

## 1. 먼저 후보와 검증 프로토콜을 고정

1. 현재 encoder revision, per-review 5개, 상품 필드, prefix, pooling, 정규화를 유지한다.
2. BM25를 동일 최선 설정으로 top-1000까지 새 run에 저장한다. 라벨로 후보를 추가하지 않는다.
   Dense/BM25 각각 100, 500, 1000 깊이의 합집합 coverage·평균 후보 수·시간을 비교한다.
   첫 LTR 실험은 coverage가 높은 합집합을 사용하고 후보 수 축소는 이후 비교한다.
3. 채택한 후보 집합은 비학습 결합과 학습 ranker가 공유한다. 두 모델 모두 같은 후보로 평가한다.
   각 후보에 대해 BM25 점수와 리뷰별 cosine을 실제로 계산한다. 저장된 top-100 밖이라는 이유로
   BM25 점수를 0으로 대체하면 안 된다. RRF의 잘린 목록 밖 기여를 0으로 두는 것은 별도 정의다.
4. seed 42의 고정 5-fold OOF 평가를 사용한다. 각 fold에서 16,000개 중 14,400개를 학습,
   1,600개를 early stopping/소규모 설정 선택에 쓰고, 남은 4,000개를 fold 평가한다.
   모든 baseline도 같은 fold에서 평가하고 OOF 예측 20,000개를 모아 비교한다.
5. 정답 상품 기준으로 묶어 분리한다. 현재 정답 상품은 20,000개 모두 달라 query 분할과 같다.
   동일 원문 리뷰가 서로 다른 train query에 중복된 경우도 현재 0개다. 근접 중복/상품군 누수는
   별도 문제이며 이번 정확 일치 검사로 검증한 것은 아니다. 모든 fold의 검색 공간은 전체 50,000개다.
6. 기존 모든 라벨을 upstream 설정 선택에 사용했으므로 이 OOF도 완전히 새 데이터에서의 평가라고
   부르지 않는다. 다만 각 query의 ranker 예측에는 해당 query의 학습 라벨을 사용하지 않는다.

## 2. 같은 임베딩에서 무엇을 학습해야 하는지 비교

| 조건 | 변경하는 것 | 답할 질문 |
|---|---|---|
| Z | 기존 E5 Top-2 | 보존할 zero-shot dense 기준 |
| H0 | BM25 + E5의 고정 equal-weight RRF, k=60 | 순위 목록 결합만으로 얼마나 개선되는가? |
| H1 | 두 신호의 단순 선형 결합 가중치 | 단순한 신호 간 비중 조정으로 충분한가? |
| H2 | Frozen-feature LambdaMART ranker | 후보별 비선형 결합/리뷰 일관성이 더 도움이 되는가? |

H0의 k=60은 기존 RRF 문헌을 따른 초기 고정값이며 이 데이터의 최적값으로 주장하지 않는다.
H1은 학습/inner validation에서만 normalization과 가중치를 결정한다. H1도 supervised tuning이다.

H2의 첫 feature 집합은 작고 해석 가능하게 둔다.

- 후보별 BM25 점수, 검색 순위/검색기 포함 여부.
- 리뷰 5개 각각과 상품의 cosine을 내림차순 정렬한 5개 값, 평균, 분산, 상위 점수 간 간격.
  정렬로 임의의 리뷰 위치에 대한 의존을 피한다. Top-2/Top-3 값도 이 신호에서 유도된다.
- 추가 ablation에서만 제목/상품명 token overlap, 숫자·모델명 일치 등의 lexical feature를 넣는다.
  브랜드를 외부에서 수집하거나 리뷰 내용을 생성하지 않는다.
- item_id/query_id, 정답 카테고리, 정답 순위는 feature로 사용하지 않는다.

Feature 배열은 `[후보 쌍 수, F]`, 출력은 후보별 scalar score다. Query 경계는 group 크기로
명시하며 한 query의 후보는 같은 split에 둔다. 라벨은 정답 1개에 1, 다른 후보에 0이다.
후보 안에 정답이 없는 학습 query는 pairwise 학습에 기여하지 않으므로 제외 수를 기록한다.
**검증에서는 제외하거나 정답을 주입하지 않고 Recall@10의 실패로 센다.**

LambdaRank의 NDCG 목적함수와 과제의 Recall@10은 같지 않다. 전체 query를 분모로 한 R@10을
주지표로 직접 계산하여 early stopping/선택에 사용하고, NDCG@10/MRR은 보조 지표로 둔다.
OOF paired 차이, fold별 변화, 새 적중/새 실패, 후보 포함 조건부 적중률과 전체 적중률을 함께 본다.
임의의 향상 임계값을 정답처럼 두지 않고, 개선의 일관성·불확실성과 실행 비용을 함께 판단한다.

## 3. 임베딩 설정을 바꿀 판단 기준

- **H2가 H0/H1보다 일관되게 개선:** 현재 임베딩으로 얻는 신호를 더 잘 사용한 결과다.
  우선 frozen encoder + LTR을 채택 후보로 삼고, encoder 교체의 추가 이익은 별도로 검증한다.
- **Train에서는 크게 개선되지만 OOF에서는 개선 안 됨:** 먼저 ranker 복잡도, 누수, regularization,
  feature와 학습 데이터 규모를 점검한다. 이것을 큰 encoder가 필요하다는 근거로 해석하지 않는다.
- **Train/OOF 모두 개선이 작음:** 단순 score feature의 한계일 수 있다. 현재 `[5,768]` 리뷰 벡터와
  `[768]` 상품 벡터에 작은 공유 projection/bilinear scoring head를 학습하는 별도 probe로
  metric 변화의 효과를 볼 수 있다. 이 역시 backbone은 frozen이며 전체 표현력의 상한을 증명하지 않는다.
- **후보 누락 또는 후보 내 유사 상품 구분 실패가 지속:** 동일 base encoder의 ranking fine-tuning,
  필요한 입력 처리 변경, 같은 계열 large 모델을 통제 실험으로 비교한다. 모델 크기만으로 해결을 가정하지 않는다.

전처리는 지금 전면 변경하지 않는다. 현재 코드의 query/passage prefix, attention-mask mean pooling,
L2 정규화, 512-token 처리는 공식 E5 사용법과 부합한다. Frozen 벡터의 ID/shape/정규화도 검증되어 있다.
따라서 확인된 구현 오류를 고치는 단계가 아니라 새로운 입력 표현의 이익을 측정하는 단계다.

후속 입력 실험은 기존 `Dense_후속_실험.md`의 TQ/TP/TQP를 사용한다. 특히 상품 description 손실을
복원하는 TP와 원래 개별 리뷰를 유지하는 TQ를 분리한다. 원문이 잘리는 문제는 ranker가 직접 복원할 수 없다.
단순 concat은 우선순위를 낮추고 통합 입력이 필요할 때 balanced/token-budget-matched 조건과 비교한다.
비잘림 그룹에서도 후보 상품 변화의 영향이 생길 수 있으므로 truncation 통계만으로 무해함을 주장하지 않는다.

## 4. Encoder ranking fine-tuning과 모델 크기 비교

과제의 명시적인 fine-tuning 비교에는 별도 run으로 E5 backbone을 ranking loss로 실제 업데이트한다.
현재 임베딩 위에 별도 ranker를 학습한 결과와 이 결과를 구분해 보고한다.

- 같은 base 모델에서 시작하고 per-review 입력과 상품 직렬화는 유지한다.
- Frozen BM25/dense가 만든 어려운 오답과 정답을 사용하고, train fold 라벨만 loss에 사용한다.
- 모든 리뷰를 독립적인 완전한 정답 설명으로 강제하기보다 query의 5개 리뷰를 묶은 점수로
  정답/오답 상품을 비교하는 pairwise 또는 listwise objective를 별도 config로 명시한다.
- 학습된 encoder의 검증 query와 **전체 catalog**를 다시 인코딩한다.
  Frozen candidate pool 재정렬만으로 새 encoder의 전체 retrieval 성능을 평가하지 않는다.
- 후보 변화 효과와 순위 변화 효과를 구분하고, frozen 기준선의 config/벡터/후보는 보존한다.
- Large 비교는 입력·검색·검증 protocol을 맞추고, 전체 catalog 및 같은 query subset을 새로 인코딩한다.
  작은 catalog만 검색한 성능으로 모델을 고르지 않는다. 비용/속도/메모리도 함께 기록한다.
- GPU 실행은 아직 시작하지 않았으며 실행 환경/시간도 미측정이다. CPU 환경에서는 먼저 H0–H2를 준비할 수 있다.

## 근거

- 프로젝트: `reports/dense_four_methods_20261104.md`, `reports/dense_lengths_20261104.md`,
  `reports/dense_kaggle_20261104.json`, `reports/hybrid_candidate_diagnostics_20261104.json`.
- [E5 공식 model card](https://huggingface.co/intfloat/e5-base-v2): prefix, mean pooling, 정규화, 최대 길이.
- [RRF 원 논문](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf): reciprocal-rank 결합과 고정 k=60.
- [LightGBM LGBMRanker](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html): query group.
- [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html#lambdarank_truncation_level):
  LambdaRank 목적과 NDCG cutoff 관련 설정. 실제 구현 시 설치 버전을 고정하고 해당 API로 검증한다.
