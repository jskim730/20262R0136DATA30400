# Dense query category 보강 결과 분석

분석일: 2026-11-10 KST. 반환 파일 `C:/Users/carpe/Downloads/query_category_dense_v1_results.zip`을 검증하고
`runs/query_category_dense_v1/`에 가져왔다. 원본 ZIP은 변경하지 않았다.

## 결론

현재 E5-large retrieval LoRA에 category를 텍스트로 추가하거나 category 벡터를 혼합하는 방법은
주 목표인 Recall@10을 개선하지 못했다. 실제 예측을 사용하는 조건은 calibration에서 baseline이 선택됐다.
정답 category를 알고 있는 oracle 조건도 평가 R@10은 기준보다 낮았다.

따라서 이번 결과는 **이 retriever와 보강 방식에서 dense의 category 추가 효과가 크게 나타날 것이라는 가설을 지지하지 않는다.**
Category 정보의 모든 활용 방식이나 category-aware 학습의 가능성을 부정하는 결과는 아니다.

### 기존 파인튜닝의 영향에 대한 해석 범위 보완

이번 실험의 backbone은 원본 E5 단독이 아니라 `lora_e5_large_category_warm_full_05` retrieval 어댑터를 적용한 모델이다.
그 run은 `ranking loss + 0.1 * review category auxiliary loss`로 학습했다.
Category auxiliary loss는 리뷰 다섯 개의 평균 표현에서 계산되며, gradient가 공유 encoder의 LoRA에도 전달된다.
별도로 만든 상품 입력 `category_lora_fold0_8epochs_v1` 어댑터를 이번 검색 진단에 사용한 것은 아니다.

따라서 category 정보가 이미 표현에 반영되어 추가 정보가 중복되거나, 원래 리뷰 입력에 맞춰 학습된 검색 표현에
새로운 category prefix를 넣어 표현이 달라졌을 가능성이 있다. 둘 모두 설명 가능한 가설이며 이번 결과로 원인을 확정하지 않는다.
원본 E5 대조군, ranking-only LoRA 대조군, category를 입력에 추가해서 학습한 retriever 대조군은 포함하지 않았다.

최소 후속 비교는 같은 query와 Top-3 집계에서 원본 E5/기존 LoRA 각각의 원본 query/정답 경로 보강을 비교하는 2x2다.
**원본 E5를 평가할 때는 원본 E5 상품 벡터를, LoRA를 평가할 때는 해당 LoRA 상품 벡터를 사용해야 한다.**
Query 쪽에서만 adapter를 끄고 기존 LoRA 상품 벡터를 그대로 사용하는 것은 이 비교가 아니다.
그 결과가 다르더라도 category 보조 loss의 역할과 ranking 파인튜닝의 역할을 분리하려면 ranking-only 대조군이 추가로 필요하다.

## 실행과 검증

- Tesla T4, FP16 autocast. 추론·평가 루프 기록 약 17.0분. 새 모델 학습은 없다.
- 카탈로그 상품 벡터 50,000개 고정. 리뷰 5개를 각각 인코딩하고 상품별 Top-3 similarity 평균을 유지했다.
- Calibration 1,000개와 evaluation 1,000개는 BM25 pilot과 같은 query다. 기존 head 학습 14,400개와 겹치지 않는다.
- 기존에 여러 번 탐색한 validation/outer 개발 분할이므로 독립적인 최종 holdout이나 Kaggle 점수가 아니다.
- ZIP SHA-256: `1a03a15c5a7c169018b860b001af50104f399e7bb185da74bd0b67480b078c53`.
- ZIP CRC·반환 파일 해시, 입력 bundle identity·runtime code identity, query/gold 순서가 일치했다.
- 전체 26개 조건의 모든 지표를 반환 rank로 재계산했다. Ungated rank의 NPY 파일 해시도 NPZ의 배열로 재구성해 일치시켰다.
- Confidence gate, category 정확도, calibration-only 선택 결과를 재현했다.
- 원본 파일 manifest와 tokenizer 파일 해시를 확인했다. 같은 tokenizer로 모든 조건의 token/truncation 통계를 정확히 재계산했다.
- 반환 ZIP에는 큰 embedding/model 파일이 없으므로 similarity score나 embedding 해시 자체를 독립적으로 재실행한 검증은 아니다.

검증 상세는 `query_category_dense_v1_analysis_20261110.json`, 재실행 스크립트는
`runs/query_category_dense_v1/analyze_20261110.py`, 가져오기 기록은 해당 run의 `import_receipt.json`에 있다.

## Evaluation 1,000개

| 방법 | R@1 | R@10 | R@100 | R@200 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| 원본 query | 32.0% | **61.3%** | 89.5% | 93.8% | **0.408432** |
| 정답 상위 2단계 텍스트 추가 | 29.5% | 57.7% | 86.9% | 92.2% | 0.378088 |
| 정답 전체 경로 텍스트 추가 | 23.5% | 54.5% | 87.6% | 95.1% | 0.322197 |
| 정답 전체 경로 벡터 혼합, alpha=0.1 | 31.3% | 60.1% | **89.8%** | **95.3%** | 0.401876 |
| 예측 상위 2단계 텍스트 추가 | 28.9% | 56.9% | 86.1% | 91.3% | 0.373886 |
| 예측 전체 경로 텍스트 추가 | 20.7% | 45.6% | 73.9% | 82.6% | 0.279692 |
| 예측 전체 경로 벡터 혼합, alpha=0.1 | 30.8% | 59.8% | 88.8% | 93.6% | 0.397574 |
| 섞은 전체 경로 텍스트 추가 | 15.5% | 29.9% | 57.2% | 67.2% | 0.198554 |

Alpha는 정규화 전 embedding의 혼합 계수다. 검색 점수에 그대로 10%의 가중치를 부여하는 것과는 다르다.
표의 oracle는 실제 미지 query에서 사용할 수 없는 정답 정보를 이용한 진단이다.

## Calibration 선택과 재현 여부

Oracle에서 선택한 `oracle_mix_d4_w0.1`의 R@10:

- Calibration: baseline 61.2% -> 62.1%, +0.9%p.
- Evaluation: baseline 61.3% -> 60.1%, -1.2%p.
- Evaluation에서 새 정답 15개, 새 오답 27개로 순감 12개.
- Paired query bootstrap 95% 구간: -2.5~+0.1%p. 개선 근거가 없으며, 이 조건의 하락을 95% 수준에서 확정할 정도도 아니다.

예측 경로 조건은 calibration에서 **baseline**이 선택됐다. Evaluation에서 조금 더 나아 보이는 조건을 다시 골라 보고하지 않는다.
예측 전체 경로 텍스트는 순감 157개, R@10 -15.7%p이며 paired 95% 구간은 -18.4~-13.1%p다.
정답 전체 경로 텍스트도 순감 68개, -6.8%p이며 구간은 -9.2~-4.4%p다.

현재 벡터 혼합에서 category의 영향력을 높일수록 평가 R@10이 낮아졌다:

| 전체 경로 벡터 혼합 | alpha=0.1 | alpha=0.25 | alpha=0.5 |
|---|---:|---:|---:|
| 정답 경로 | 60.1% | 58.3% | 42.0% |
| 예측 경로 | 59.8% | 54.9% | 30.4% |

## 분류 오류만의 문제인가

기존 리뷰 category 보조 head의 evaluation 정확도는 깊이별 **92.2 / 74.5 / 60.1 / 41.5%**다.
이는 query 분류 전용 모델을 새로 학습한 결과가 아니며 기존 상품 분류 결과와 직접 비교하지 않는다.

잘못된 경로의 추가는 특히 해롭다. 다만 **예측 경로가 맞았던 query에서도 추가가 불리했다.**

| 예측이 맞은 query만 비교 | 개수 | 원본 R@10 | 정답/예측 경로 텍스트 추가 R@10 |
|---|---:|---:|---:|
| 상위 2단계 정답 | 745 | 60.94% | 57.85% |
| 전체 경로 정답 | 415 | 62.17% | 56.63% |

따라서 분류 정확도만 높이면 현재 보강 방식의 R@10 문제가 해결된다고 보기는 어렵다.
전체 query가 정확하게 분류되는 oracle 조건도 현재 retriever에서는 원본보다 낮았다.

## Confidence gate의 해석

- 2단계 confidence >=0.8: 436/1,000개 적용, category 정확도 91.97%.
- 전체 경로 confidence >=0.8: 6/1,000개만 적용, 이 6개 중 4개가 정답.
- 전체 경로의 gated 혼합 결과가 baseline과 같아 보이는 것은 대부분 query를 그대로 두었기 때문일 수 있다.
  안정적인 개선이나 잘 보정된 고정밀 분류 정책으로 해석하지 않는다.
- 2단계 혼합 alpha=0.1, gate=0.8도 R@10 61.3%로 같고 MRR@10은 0.401934로 기준 0.408432보다 낮았다.

## 잘림 또는 precision 때문인가

10,000개 리뷰 중 baseline에서 잘린 리뷰는 88개(0.88%), 정답 전체 경로 추가에서는 97개(0.97%)였다.
실제 추가 잘림의 영향을 제거하기 위해 두 조건 모두 잘리지 않는 evaluation query만 다시 비교했다.

| 잘림 없는 동일 query | 개수 | 원본 R@10 | 보강 R@10 | 차이 |
|---|---:|---:|---:|---:|
| 정답 상위 2단계 텍스트 | 960 | 60.83% | 56.98% | -3.85%p |
| 정답 전체 경로 텍스트 | 959 | 60.79% | 53.60% | -7.19%p |
| 예측 전체 경로 텍스트 | 959 | 60.79% | 44.42% | -16.37%p |

따라서 잘림만으로 주된 하락을 설명할 수 없다.

기존 BF16 cache와 새 FP16 baseline의 평균 리뷰 cosine은 0.999871, 최소 0.997512다.
Exact gold rank는 전체 2,000개 중 483개에서 달라졌지만 evaluation R@10은 양쪽 모두 61.3%, R@200도 93.8%였다.
모든 조건은 같은 새 FP16 baseline과 비교했으므로 이전 cache와의 작은 수치 차이를 보강 효과로 세지는 않았다.

## Recall@200의 작은 긍정 신호

Calibration에서 선택한 oracle 혼합 alpha=0.1은 R@200을 93.8% -> 95.3%로 높였다.
200위 기준 새 정답 17개, 새 탈락 2개로 순증 15개이고 paired 95% 구간은 +0.7~+2.4%p다.
이는 같은 조건의 R@10 하락과 함께 나타난다. 여러 지표를 확인한 부차적인 oracle 진단이며,
실제 예측 혼합 alpha=0.1에서는 R@200 93.6%로 이 이득이 재현되지 않았다.

후보 200개를 후속 reranker에 넘기는 용도의 가능성은 남아 있지만, 현재 결과로 배포 가능한 개선을 주장할 수 없다.

## 해석과 다음 판단

사용자가 의도한 다음 단계는 **현재 adapter에 category를 붙인 query로 retrieval-only 추가 학습을 하고 hard negatives를 갱신하는 것**이다.
이 결과는 encoder를 동결한 추론 보강 진단이므로 그 학습 가설을 검증하지 않았다.
따라서 이를 근거로 category labeling을 통한 Stage-2 학습을 낮은 우선순위로 결정하지 않는다.
구체적인 비교와 구현 범위는 `docs/Query_category_stage2_설계.md`에 정리했다.

가능한 설명은 category 공통 의미가 특정 상품을 구분하는 리뷰 단서를 희석하거나,
현재 retriever가 category를 추가한 입력 형식/벡터 혼합을 검색 목적에 맞게 학습하지 않았다는 것이다.
두 원인의 기여를 분리한 ablation은 수행하지 않았으므로 원인 확정이 아닌 해석이다.

현재 **이 retrieval LoRA를 그대로 사용하는 R@10 목표**에서는 원래 query와 Top-3 집계를 유지하는 것이 타당하다.
이 결과만으로 원본 dense backbone에서의 category 효과나 query category 분류기/보강 retriever 추가 학습의 우선순위까지 판단하지 않는다.
기존 파인튜닝과 동결 보강의 상호작용에는 위의 원본/LoRA 비교가 유용하다.
사용자의 추가 학습 가설에는 **원본 query로 retrieval-only 추가 학습한 대조군**과 category-conditioned 추가 학습의 비교가 우선이다.
기존 query 표현을 보존하면서 reranking feature로 학습하는 방식도 별도 가설이다.
그 학습의 효과나 최선의 backbone은 이번 실험에서 확인하지 않았다.

이번 분석은 학습/검색 runtime 코드와 기존 입력 ZIP을 수정하지 않았다.
