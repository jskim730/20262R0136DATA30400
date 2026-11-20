# Query category path를 활용한 BM25 진단

2026-11-09 KST. 실행 결과는 `runs/query_category_bm25_pilot_20261109/`에 있다.

## 질문과 실험 범위

리뷰 query의 상품 종류를 category path로 보강하면 검색이 좋아지는지 먼저 확인했다.
카탈로그는 원래 50,000개 상품의 title/store/features/description을 유지했으며 category 라벨은 추가하지 않았다.
원본·canonical processed 입력과 BM25/LoRA/vector artifact 해시를 검증했다. 리뷰 원문을 출력하거나 외부 모델에 보내지 않았다.

기존 LoRA validation 1,600개에서 seed 42로 1,000개를 선택하여 확장 방식을 고르고,
기존 outer 4,000개에서 별도로 1,000개를 선택하여 확인했다. 두 그룹 및 기존 query-head 학습 14,400개는 겹치지 않는다.
다만 기존에 탐색한 개발 데이터이며, 완전히 새로운 독립 holdout은 아니다.

## 확장 방법

- Baseline: 기존 BM25, k1=8, b=1, log query TF, high-DF threshold=0.5.
- Oracle: query의 제공 정답 경로를 사용한다. 실제 미지 query에서 사용 가능한 성능이 아니라 활용 가능성을 보는 진단이다.
- Predicted: 기존 retrieval LoRA의 리뷰 category 보조 head를 재사용했다. 입력은 검증된 캐시의 `[B,5,1024]` 리뷰 벡터이며,
  모델 예측에 정답 상품/상품 벡터/정답 경로는 사용하지 않았다. 각 깊이의 marginal argmax prefix를 사용했다.
- Literal append: 리뷰 다섯 개를 합친 query 뒤에 경로를 한 번 붙인다. 기존 query TF 변환을 정확히 유지했다.
- Weighted: `BM25(review query, product) + w * BM25(category prefix, product)`로 category를 별도 가중한다.
- 탐색: 깊이 1~4, 가중치 1/2/4/8, 예측 confidence gate 0/0.8. Baseline 포함 61개 recipe를 계산했다.
  선택에는 calibration 1,000개의 Recall@10, 동률 MRR@10만 사용했다. evaluation에서 다시 선택하지 않았다.

## 확인 그룹 1,000개 결과

| 방법 | Recall@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| Baseline | 40.4% | 73.3% | 0.232052 |
| Oracle: 정답 전체 경로를 한 번 추가, calibration 선택 | 40.1% | 75.7% | 0.232619 |
| Predicted: 예측 전체 경로를 한 번 추가, 고정 참고 방식 | 39.8% | 73.0% | 0.225556 |
| Predicted: 2단계 prefix 별도 score, w=1, calibration 선택 | 40.7% | 73.1% | 0.230583 |
| 정답 경로를 섞은 control, oracle 선택 recipe와 동일한 처리 | 39.9% | 71.7% | 0.229879 |

Oracle 선택 방식은 calibration에서 38.3% -> 39.7%였으나 확인 그룹에서는 40.4% -> 40.1%였다.
확인 그룹의 R@10은 36개를 새로 맞히고 39개를 놓쳐 순감 3개다. 차이의 paired query bootstrap 95% 구간은 -2.0~+1.4%p다.

예측 기반 선택 방식은 16개를 새로 맞히고 13개를 놓쳐 순증 3개다. R@10 차이는 +0.3%p이며,
paired query bootstrap 95% 구간은 -0.8~+1.4%p다. 현재 표본으로 일관된 R@10 개선을 확인했다고 말하기 어렵다.
Oracle과 predicted는 서로 다른 recipe이므로 이 두 숫자로 category 정확도에 따른 단조 성능 변화를 주장할 수 없다.

## Query category 정확도

| 깊이 | Calibration | 확인 그룹 |
|---|---:|---:|
| 1 | 91.8% | 92.2% |
| 2 | 75.5% | 74.4% |
| 3 | 58.9% | 60.0% |
| 전체 경로 | 38.7% | 41.4% |

이 head는 retrieval 학습의 보조 목적이었으므로 query 분류 전용 모델의 최선 결과가 아니다.
기존 상품 입력 Category LoRA의 약 80.6%와는 입력과 평가 표본이 달라 직접 비교하지 않는다.

## 판단과 후속 방향

Query에서 category를 추론하여 검색을 보강하는 가설은 검토할 가치가 있다. 다만 category 이름을 단순 추가하는 것만으로
최종 목표 R@10이 좋아진다는 근거는 이 진단에서 약하다. 정답 전체 경로를 넣어도 큰 R@10 개선은 나타나지 않았다.
이 결과를 query category 활용 전체의 한계라고 해석하지 않는다. dense 재인코딩, category 관계를 활용한 soft reranking,
학습된 feature 결합은 이번 실험에서 검증하지 않았다.

Oracle 전체 경로 추가의 R@100은 73.3% -> 75.7%로 늘었다. 더 넓은 후보 검색에서의 활용 가능성과
최종 Top-10 순위 품질은 구분해야 한다. 실제 예측 경로에서는 이 R@100 증가가 재현되지 않았다.

새 query 분류 실험은 **리뷰 다섯 개 -> category path**를 입력/출력으로 삼아야 한다.
당시 상품용 DeBERTa 노트북은 title/features 입력용이어서 query 분류 성능을 직접 측정할 수 없었다(이후 query SSL 전환 시 삭제).
상품 분류 패키지는 별도 baseline으로 보존했다. 이번 요청에서는 새 Colab 학습을 시작하거나 기존 패키지를 덮어쓰지 않았다.

## 검증과 재실행

- 테스트 3개: literal append와 전체 BM25 재계산의 일치, 순위 tie 처리, calibration-only 선택.
- 2,000개 모두 baseline 순위를 기존 Top-100 cache와 query별로 재현했다.
- 원본 데이터/캐시/vector/head의 입력 provenance 및 query 순서를 검증했다.
- 로컬 CPU 실행 시간: 약 37.7초. 새로운 backbone 학습이나 dense 재인코딩은 수행하지 않았다.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_query_category_bm25.py -v
.\.venv\Scripts\python.exe scripts/query_category_bm25.py --run-id query_category_bm25_new_id
```

결과의 `summary.json`, `ranks.npz`, `query_ids.json`, `config.json`으로 상품별 개선/악화와 설정을 추적할 수 있다.
