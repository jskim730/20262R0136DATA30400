# Frozen E5 Top-2 Kaggle 결과

기록일: 2026-11-04 KST. 사용자가 프로젝트 대화에서 보고한 Recall@10은
**0.49561 (49.561%)**다. 제출 ID와 leaderboard split은 제공되지 않았으며,
온라인에서 독립적으로 확인한 값은 아니다.

사용자 결정(2026-11-04): 이 제출을 zero-shot dense 기준선으로 유지한다.
E5 가중치의 추가 학습은 없었으며 Top-2 점수 결합 방식은 개발 데이터에서 선택했다.
Top-3 추가 제출은 진행하지 않는다.

| 항목 | 값 |
|---|---|
| 방식 | Frozen E5-base-v2, 상품별 리뷰 유사도 상위 2개 평균, exact search |
| 로컬 개발 Recall@10 | 0.47495, 방법 선택에 사용한 정답 쿼리 20,000개 |
| Kaggle Recall@10 | **0.49561**, 사용자 보고 |
| 비교 BM25 Kaggle Recall@10 | 0.41957, 이전 사용자 보고 |
| 보고값 기준 BM25 대비 차이 | **+7.604%p** |
| 선택 run | `dense_four_20261104_full`, 조건 `top2` |
| 테스트 run | `dense_top2_20261104_test_full` |

- [제출 CSV](../runs/dense_top2_20261104_test_full/dense_top2_submission.csv)
- CSV SHA-256: `6b2119155e3d53e3d094f03ff17611f96c440229b150186ccf4bb10b98cca9cf`
- [제출 설정](../configs/dense_top2_submission.json)
- [점수·파일 연결 기록](dense_kaggle_20261104.json)
- [CSV 생성·검증 기록](dense_top2_submission_20261104.md)
- [로컬 네 방식 비교](dense_four_methods_20261104.md)

생성 당시의 run summary·코드 snapshot·후보·CSV는 수정하지 않았다.
새 점수는 reports와 실험 register의 연결된 Top-2 조건에 기록했다.
다른 dense 조건이나 향후 학습·하이브리드 방식의 점수로 확장하지 않는다.
