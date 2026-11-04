# E5 Top-2 제출 파일 생성 기록

생성일: 2026-11-04 KST. 상태: CSV 생성·검증 완료, 사용자 보고 Kaggle Recall@10 **0.49561**.

- 제출 파일: [dense_top2_submission.csv](../runs/dense_top2_20261104_test_full/dense_top2_submission.csv)
- 방식: frozen E5-base-v2, 상품별 리뷰 유사도 상위 2개 평균, 전체 50,000개 상품 exact search.
- 테스트 19,858개 쿼리, 11개 컬럼, 쿼리 원본 순서, 행마다 서로 다른 유효 상품 ID 10개.
- 개발 Recall@10: 47.495%. 이 수치는 테스트/Kaggle 점수가 아니다.
- CSV SHA-256: `6b2119155e3d53e3d094f03ff17611f96c440229b150186ccf4bb10b98cca9cf`
- 크기: 1,568,893 bytes. 실행 시간: 214.12초.
- 원본·임베딩·선택 run 해시 검증. 학습 32개 재검색의 후보와 점수가 개발 결과와 완전히 일치.
- 관련 합성 검사 9개 통과. 전체 CSV 행과 저장 후보 일치, smoke/full 첫 32개 후보·점수 일치.
- Kaggle 업로드는 사용자가 진행했다. Recall@10 **0.49561**을 보고했으며, submission ID/split은 미확인이다.
  [점수 기록](dense_kaggle_20261104.md)은 사용자 보고에 근거하며 온라인 독립 검증은 하지 않았다.

## 재현

```powershell
& .\.venv\Scripts\python.exe scripts/submit_dense.py --full
```

입력으로 보존된 encoder/import manifest/선택 개발 run이 필요하다. [실행 방법](../docs/Dense_검색_실행방법.md).
[기계 판독 기록](dense_top2_submission_20261104.json).
