# 확정 전처리 모델 제출 기록

2026-11-06 KST에 전체 테스트 쿼리 19,858개에 대한 제출 CSV를 생성·검증했다.
같은 날 사용자가 보고한 Kaggle Recall@10을 각 제출 파일에 연결했다.
Kaggle submission ID와 리더보드 구분(public/private)은 미확인이다.

| 조건 | 연결된 개발 R@10 | 제출 파일 | Kaggle R@10 (사용자 보고) |
|---|---:|---|---|
| 확정 전처리 BM25 | 0.39675 | [bm25_submission.csv](../runs/bm25_processed_20261106_test_full/bm25_submission.csv) | 0.42149 |
| 확정 전처리 frozen E5-large-v2 Top-2 | 0.49105 | [dense_top2_submission.csv](../runs/dense_e5_large_top2_20261106_test_full/dense_top2_submission.csv) | 0.51082 |
| 확정 전처리 E5-large LoRA Top-3 | 0.61340 | [lora_e5_large_top3_submission.csv](../runs/dense_lora_e5_large_top3_20261106_test_full/lora_e5_large_top3_submission.csv) | 0.62856 |
| 확정 전처리 E5-large LoRA Top-3 80% + BM25 20%, 쿼리별 Min-Max | 0.65720 | [lora_e5_top3_bm25_minmax_80_20_submission.csv](../runs/lora_bm25_minmax_80_20_20261106_test_full/lora_e5_top3_bm25_minmax_80_20_submission.csv) | **0.66602** |

개발 점수는 방법 선택에 사용한 labeled query 20,000개 결과이며 독립 holdout 점수가 아니다.
기존 사용자 보고 Kaggle 0.42088은 초기 conservative_v1 BM25, 0.49561은 raw E5-base Top-2다.
이전 점수를 새 조건에 옮겨 기록하지 않았다.

LoRA와 BM25를 결합한 제출은 쿼리마다 카탈로그 전체의 점수를 각각 Min-Max 정규화했다. 사용자 보고 Kaggle Recall@10은 LoRA Top-3 단독 대비 3.746%p 높았다. 생성 기록에 입력·체크포인트·CSV 해시와 19,858행 × 11열 검증 결과를 보존했다. [개발 비교](../runs/lora_bm25_fusion_full_20261106/summary.json) · [제출 생성 기록](../runs/lora_bm25_minmax_80_20_20261106_test_full/summary.json)

## 초기 BM25 및 frozen E5 제출의 조건과 재현

- BM25: 기존 `configs/bm25.json`, k1=8, b=1, log query weighting, high_df_threshold=0.5, 상품 네 필드. Top-100 후보를 저장하고 상위 10개를 제출한다.
- Dense: 기존 AWS E5-large-v2 벡터, BF16 계산 / FP32 저장. CPU FP32 exact search, 상품별 리뷰 점수 Top-2 평균, batch 32, 4 threads, seed 42. 새 config는 기존 개발 run의 summary 해시를 고정한다.
- 두 조건 모두 현재 `data/processed/`의 동일한 catalog/test 입력을 사용한다. 재튜닝·재인코딩·학습은 수행하지 않았다.

```powershell
.\.venv\Scripts\python.exe scripts/bm25.py --config configs/bm25.json --datasets test_queries --full --run-id bm25_processed_20261106_test_full
.\.venv\Scripts\python.exe scripts/submit_dense.py --config runs/dense_e5_large_top2_20261106_test_full/config.json --full --run-id dense_e5_large_top2_reproduction
```

기존 run은 덮어쓰지 않으므로 재현할 때는 새 run-id를 지정한다.
E5-large 명령은 보관된 설정과 당시의 호환 임베딩 및 개발 평가 산출물이 필요하다.

## 초기 BM25 및 frozen E5 제출의 검증

- 제공 원본 7개의 크기/SHA-256, 현재 전처리 세 JSON의 해시와 ID·순서·metadata 보존 확인.
- 두 CSV 모두 19,858행 × 11열. 전체 test query 순서, 유효한 catalog ID, 행별 상품 10개 중복 없음, 저장된 검색 후보와 CSV 내용의 정확한 일치 확인.
- 전체 후보의 shape/dtype, index 범위, 중복, NaN/Inf, 점수 내림차순과 동점 순서 확인. 새 run의 기록된 산출물 해시 전부 재검증.
- BM25 개발 query 32개의 top-100 index/float64 score, Dense 개발 query 32개의 top-10 index/FP32 score가 기존 개발 결과와 정확히 일치.
- 기존 `test_dense_submission.py`와 `test_bm25.py`의 15개 테스트 통과. 임시 경로 권한 문제는 테스트 임시 폴더를 작업 공간에 지정해 해결했다.

[생성 당시 파일 검증 JSON](submissions_processed_20261106.json)과 [사용자 보고 Kaggle 점수 JSON](submissions_processed_kaggle_20261106.json)을 별도로 저장했다.
제출 파일 재검증은 `python runs/submissions_processed_20261106_verification/verify.py`로 실행한다.

| 파일 | SHA-256 |
|---|---|
| BM25 | `3960909fd6d35a32a8dccb4495386c40526708af738ecee7317cea70ee2e2817` |
| E5-large Top-2 | `a8cb4c107252ed0cc4b7426d60f9d10d669feb895918c878df48a3303d9a8a9a` |

## 2026-11-13 frozen E5-large 카테고리 경로 추가 비교

TITAN Xp에서 같은 frozen `intfloat/e5-large-v2`로 두 조건의 테스트 리뷰를 FP32로 인코딩했다. 두 조건은 기존 상품 벡터 50,000개와 상품별 리뷰 점수 Top-2 평균을 공유한다. 카테고리 조건은 epoch 17 RoBERTa가 예측한 전체 경로를 리뷰마다 앞에 붙였다. RoBERTa의 SSL에는 정답이 없는 테스트 쿼리 리뷰를 사용했다.

| 조건 | 제출 파일 | Kaggle Recall@10 (사용자 보고) | CSV SHA-256 |
|---|---|---:|---|
| 기존 전처리 리뷰 | [baseline_submission.csv](../runs/frozen_e5_category_20261113/baseline_submission.csv) | 0.51133 | `9e0c18092507c8d9740fc71074fec229e7f99a4e93ffc945a2edd5c537e23b8c` |
| 예측한 전체 category path를 리뷰 앞에 추가 | [category_path_submission.csv](../runs/frozen_e5_category_20261113/category_path_submission.csv) | 0.44737 | `7b3ec21daeda075e2b88b29f89a780d7b9f050d8f688a9c32abc8867f0865b7a` |

두 CSV 모두 테스트 쿼리 19,858개를 기존 제출 순서로 포함하며, 행마다 카탈로그 내 상품 ID 10개가 중복 없이 들어 있다. 카테고리 경로 추가 조건은 같은 런타임의 baseline 대비 Recall@10이 0.06396 (6.396%p) 낮았다. Kaggle submission ID와 리더보드 구분은 미확인이다.
