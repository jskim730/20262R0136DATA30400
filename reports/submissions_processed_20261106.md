# 확정 전처리 BM25 / E5-large Top-2 제출 파일

2026-11-06 KST. 두 조건은 이전까지 개발 평가만 완료했고 제출 CSV는 없었다.
이번에 전체 테스트 19,858개를 검색해 아래 파일을 생성·검증했다. Kaggle 업로드는 하지 않았으며 점수는 미측정이다.

| 조건 | 연결된 개발 R@10 | 제출 파일 | Kaggle R@10 |
|---|---:|---|---|
| 확정 전처리 BM25 | 0.39675 | [bm25_submission.csv](../runs/bm25_processed_20261106_test_full/bm25_submission.csv) | 미측정 |
| 확정 전처리 frozen E5-large-v2 Top-2 | 0.49105 | [dense_top2_submission.csv](../runs/dense_e5_large_top2_20261106_test_full/dense_top2_submission.csv) | 미측정 |

개발 점수는 방법 선택에 사용한 labeled query 20,000개 결과이며 독립 holdout 점수가 아니다.
기존 사용자 보고 Kaggle 0.42088은 초기 conservative_v1 BM25, 0.49561은 raw E5-base Top-2다.
이전 점수를 새 조건에 옮겨 기록하지 않았다.

## 조건과 재현

- BM25: 기존 `configs/bm25.json`, k1=8, b=1, log query weighting, high_df_threshold=0.5, 상품 네 필드. Top-100 후보를 저장하고 상위 10개를 제출한다.
- Dense: 기존 AWS E5-large-v2 벡터, BF16 계산 / FP32 저장. CPU FP32 exact search, 상품별 리뷰 점수 Top-2 평균, batch 32, 4 threads, seed 42. 새 config는 기존 개발 run의 summary 해시를 고정한다.
- 두 조건 모두 현재 `data/processed/`의 동일한 catalog/test 입력을 사용한다. 재튜닝·재인코딩·학습은 수행하지 않았다.

```powershell
.\.venv\Scripts\python.exe scripts/bm25.py --config configs/bm25.json --datasets test_queries --full --run-id bm25_processed_20261106_test_full
.\.venv\Scripts\python.exe scripts/submit_dense.py --config configs/dense_e5_large_top2_submission.json --full --run-id dense_e5_large_top2_20261106_test_full
```

기존 run은 덮어쓰지 않으므로 재현할 때는 새 run-id를 지정한다.

## 검증

- 제공 원본 7개의 크기/SHA-256, 현재 전처리 세 JSON의 해시와 ID·순서·metadata 보존 확인.
- 두 CSV 모두 19,858행 × 11열. 전체 test query 순서, 유효한 catalog ID, 행별 상품 10개 중복 없음, 저장된 검색 후보와 CSV 내용의 정확한 일치 확인.
- 전체 후보의 shape/dtype, index 범위, 중복, NaN/Inf, 점수 내림차순과 동점 순서 확인. 새 run의 기록된 산출물 해시 전부 재검증.
- BM25 개발 query 32개의 top-100 index/float64 score, Dense 개발 query 32개의 top-10 index/FP32 score가 기존 개발 결과와 정확히 일치.
- 기존 `test_dense_submission.py`와 `test_bm25.py`의 15개 테스트 통과. 임시 경로 권한 문제는 테스트 임시 폴더를 작업 공간에 지정해 해결했다.
- 기존 baseline 데이터·벡터·제출 CSV와 점수 기록을 보존했다. 실험 목록에는 새 제출 경로를 연결하고 Kaggle 점수는 빈 값으로 유지했다.

검증 상세: [JSON](submissions_processed_20261106.json).
재검증: `python runs/submissions_processed_20261106_verification/verify.py`.

| 파일 | SHA-256 |
|---|---|
| BM25 | `3960909fd6d35a32a8dccb4495386c40526708af738ecee7317cea70ee2e2817` |
| E5-large Top-2 | `a8cb4c107252ed0cc4b7426d60f9d10d669feb895918c878df48a3303d9a8a9a` |

실제 Kaggle 제출 뒤 각 파일의 점수와 submission ID/public-private 구분을 연결해 기록하면 된다.
