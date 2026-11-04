# Cleaning BM25 Kaggle 제출 결과

기록일: 2026-11-04 KST. 사용자가 이 프로젝트 대화에서 보고한 Kaggle Recall@10은 **0.42088 (42.088%)**다.
직전에 준비한 cleaning BM25 제출 CSV에 연결해 기록했다. 온라인으로 독립 확인하지 않았으며 submission ID와 public/private 구분은 제공되지 않았다.

| 항목 | 원본 BM25 | Cleaning BM25 | 변화 |
|---|---:|---:|---:|
| 개발 Recall@10 | 39.410% | 39.530% | +0.120%p |
| Kaggle Recall@10 — 사용자 보고 | 41.957% | **42.088%** | **+0.131%p** |

- BM25 설정은 기존과 동일: k1=8, b=1, log query weighting, high_df_threshold=0.5, 상품 네 필드.
- 비교 변경점은 conservative_v1 cleaning이며, 재튜닝/encoder 학습을 수행하지 않았다.
- 제출 파일: `runs/bm25_cleaned_20261104_test_full/bm25_submission.csv`
- SHA-256: `f56071ad3ac84469e0d222ad41e76f7f21fff0b7ef193423c462dd39bbf42be5`
- 제출 CSV는 19,858행 × 11열, query 순서 및 행별 유효하고 중복 없는 상품 10개를 검증했다.
- [상세 provenance 및 점수 JSON](bm25_cleaned_kaggle_20261104.json)
- [Cleaning 전후 개발 결과](bm25_cleaning_20261104.md)
- [제출 파일 검증](bm25_cleaned_submission_20261104.md)
- [기존 BM25 Kaggle 기록](bm25_kaggle_20261103.md)

원본·벡터·생성 당시 run summary/후보/점수/제출 CSV 및 기존 점수 기록은 보존했다. 개발 지표는 model-selection 결과이며 Kaggle 점수와 구분한다.
