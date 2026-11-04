# E5 Top-3 외부 비교 후보

생성일: 2026-11-04 KST. 상태: 전체 CSV 생성·검증 완료, Kaggle 점수 미확인.

사용자 결정(2026-11-04): 추가 제출하지 않는다. CSV와 로컬 결과는 보존하며,
기존 Top-2의 0.49561을 zero-shot dense 기준선으로 사용한다.

- 제출 파일: [dense_top3_submission.csv](../runs/dense_top3_20261104_test_full/dense_top3_submission.csv)
- Frozen E5-base-v2, 전체 상품 exact search, 상품별 리뷰 유사도 상위 3개 평균.
- 19,858행 × 11컬럼. 원본 쿼리 순서, 행마다 서로 다른 유효 상품 10개.
- 로컬 개발 Recall@10 47.890%, Top-2 47.495%. 차이 +0.395%p, paired 95% 구간 [-0.025, +0.820]%p.
- 현재 확인된 Top-2 Kaggle 기준선은 사용자 보고 0.49561. Top-3의 점수로 사용하지 않는다.
- CSV SHA-256: `368a3e3bb48050e3629e75d7ac363bd4d45b50c64ec2858aed2f8cebe3e24537`
- 크기: 1,568,893 bytes. 실행 시간: 450.26초.
- 전체 CSV 행과 저장 후보를 대조하고 smoke/full 첫 32개 후보·점수 일치를 확인했다.
- 전체 테스트 33개 통과. 기존 Top-2 CSV와 생성 run은 보존했다.

```powershell
& .\.venv\Scripts\python.exe scripts/submit_dense.py --config configs/dense_top3_submission.json --full
```

[Top-m 비교](dense_topm_20261104.md), [기계 판독 기록](dense_top3_submission_20261104.json).
