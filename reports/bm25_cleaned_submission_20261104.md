# Cleaning BM25 테스트 제출 파일

- 파일: `runs/bm25_cleaned_20261104_test_full/bm25_submission.csv`
- SHA-256: `f56071ad3ac84469e0d222ad41e76f7f21fff0b7ef193423c462dd39bbf42be5`
- 19,858행 × 11열. Query 순서 일치, 행별 유효하고 중복 없는 상품 ID 10개 확인.
- 전체 catalog 50,000개 검색, top-100 저장, 제출에는 top-10 사용.
- 개발 조건: Recall@10 39.530%, k1=8, b=1, log query weighting, high_df_threshold=0.5.
- 개발 run과 config/코드/전처리 manifest/catalog 통계 일치 검증.
- 이전 원본 BM25 테스트 대비 top-10 순서/구성 변경 query: 2,375개, 구성 변경 query: 1,681개.
- 테스트 정답이 없어 성능을 로컬에서 평가하지 않았다. 2026-11-04 사용자가 Kaggle Recall@10 **0.42088**을 보고했다. 온라인 독립 확인은 하지 않았다. [점수 기록](bm25_cleaned_kaggle_20261104.md).
- 기존 원본 BM25 및 E5 제출 파일은 보존했다.

```powershell
.\.venv\Scripts\python.exe scripts/bm25.py --config configs/bm25_best_local_20261103.json --datasets test_queries --full --run-id bm25_cleaned_20261104_test_full --processed-dir data/processed/cleaning_conservative_v1_20261104 --processed-manifest-sha256 5d1324a4f283736aaf5b356ec9684fbdf18319d3dbb62a777fa1a505986887cf
```

기존 run은 덮어쓰지 않는다. 재현하려면 새 run-id를 지정한다. 검증 상세와 선택한 개발 결과의 해시는 같은 이름의 JSON에 기록했다.
