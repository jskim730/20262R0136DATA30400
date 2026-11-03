# BM25 단독 개선 결과

실행일: 2026-11-03 KST. suite: `bm25_tune_20261103_v1`.

상태: 로컬 핵심 실험과 최종 테스트 CSV 생성·검증 완료.
최선 k1=8, b=1 조건의 Kaggle Recall@10은 사용자 보고 **0.41957**이며,
[제출 결과 기록](bm25_kaggle_20261103.md)에 출처와 파일 해시를 보존했다. 다른 조건의 Kaggle 점수는 미확인이다.

후속 [k1/b 통제 비교](bm25_kb_interaction_20261103.md)에서 최종 전처리를 고정하고
k1=8의 b 범위를 추가 확인했다. 아래 표는 당시 결과를 그대로 보존한다.

## 전체 정답 데이터 20,000개 결과

| 조건 | Recall@10 | Recall@100 | MRR@10 | 기준선 대비 새 적중 / 새 실패 |
|---|---:|---:|---:|---:|
| baseline | 17.415% | 45.950% | 0.078788 | 0 / 0 |
| P1_log_full | 23.575% | 53.265% | 0.112831 | 1503 / 271 |
| P1_review_presence_full | 22.445% | 52.025% | 0.106188 | 1398 / 392 |
| P2_no_store_full | 23.160% | 52.795% | 0.109801 | 1448 / 299 |
| P3_k20_b100_full | 34.020% | 67.460% | 0.178879 | 3441 / 120 |
| P3_k12_b100_full | 28.575% | 60.485% | 0.144540 | 2374 / 142 |
| P4_df50_full | 34.350% | 68.270% | 0.179512 | 3517 / 130 |
| P5_k80_full | 39.410% | 75.845% | 0.213269 | 4856 / 457 |
| P5_k40_full | 38.920% | 74.050% | 0.210872 | 4537 / 236 |
| P5_raw_ablation_full | 20.770% | 59.070% | 0.099463 | 1859 / 1188 |

최종 제출 후보 `P5_k80_full`의 로컬 Recall@10은 **39.410%**, 기준선보다 **21.995%p** 높다.
이는 옵션 선택에 사용한 개발 데이터 전체의 평가값이며 독립적인 holdout 성능이나 Kaggle 점수가 아니다.

## 개발용 4,000개 선별

| 조건 | Recall@10 | Recall@100 |
|---|---:|---:|
| 기준선(동일 4,000개) | 17.125% | 46.375% |
| P1_binary_screen | 21.800% | 48.400% |
| P1_log_screen | 24.325% | 53.625% |
| P1_review_presence_screen | 22.375% | 52.125% |
| P1_review_length_normalized_screen | 17.075% | 45.825% |
| P2_no_description_screen | 23.150% | 49.500% |
| P2_no_store_screen | 23.625% | 53.025% |
| P2_title_features_screen | 22.775% | 48.950% |
| P3_k06_b000_screen | 4.775% | 21.525% |
| P3_k06_b075_screen | 17.825% | 43.850% |
| P3_k06_b100_screen | 21.500% | 49.775% |
| P3_k12_b000_screen | 4.700% | 22.200% |
| P3_k12_b100_screen | 28.925% | 60.950% |
| P3_k20_b000_screen | 4.525% | 22.350% |
| P3_k20_b075_screen | 27.725% | 59.975% |
| P3_k20_b100_screen | 34.700% | 67.950% |
| P4_df50_screen | 35.275% | 68.575% |
| P4_df80_screen | 34.675% | 68.100% |
| P5_k40_screen | 39.350% | 74.100% |
| P5_k80_screen | 40.375% | 75.950% |
| P5_original_parameters_screen | 24.575% | 55.425% |
| P5_raw_ablation_screen | 20.675% | 59.125% |

## 단계별 선택

- P1: `baseline` → `P1_log_full`
- P2: `P1_log_full` → `P1_log_full`
- P3: `P1_log_full` → `P3_k20_b100_full`
- P4: `P3_k20_b100_full` → `P4_df50_full`
- P5: `P4_df50_full` → `P5_k80_full`
- P5A: `P5_k80_full` → `P5_k80_full`

동률은 Recall@10, MRR@10, parent 우선, config 고정 정렬로 처리한다. 실행시간은 선택에 사용하지 않는다.

## 최종 테스트 산출물

- `P5_k80_full`: [configs/bm25_best_local_20261103.json](../configs/bm25_best_local_20261103.json), [테스트 CSV](../runs/bm25_tune_20261103_v1_test_P5_k80_full/bm25_submission.csv)
- `P5_k40_full`: [configs/bm25_runner_up_local_20261103.json](../configs/bm25_runner_up_local_20261103.json), [테스트 CSV](../runs/bm25_tune_20261103_v1_test_P5_k40_full/bm25_submission.csv)

## 재현

```powershell
& .\.venv\Scripts\python.exe scripts/bm25.py --config configs/bm25_best_local_20261103.json --full
```

해당 단일 명령은 원본 데이터가 있으면 과거 suite/run 파일 없이 실행할 수 있다. 별도 모델 다운로드나 GPU는 필요 없다.

## 재개 및 검증

- 원본 7개 파일의 크기/SHA-256과 모든 실행 산출물 해시 재검증.
- 각 결과의 query 순서, 100개 후보의 범위·유일성·점수 정렬·유한성, 지표 재계산 확인.
- 17개 합성 검사 통과. 실제 train/test 각 32개에서 기존 기준선 후보/점수 완전 일치 확인.
- 재개 시 실제 쿼리 32개에서 이전 병렬 실행과 새 직렬 실행의 후보/점수 완전 일치 확인.
- 미완료 P2 title+features 실행은 보존하고 별도 retry run에서 처음부터 재실행.
- 완료된 run은 config/입력/점수/해시 검증 후 재사용. 중단 전후 코드 snapshot을 suite 안에 보존.
- 전체 train 평가는 옵션 선택용 개발 평가다. 새 holdout 분할이나 모델 파인튜닝은 하지 않았다.
- 필드별 가중합과 stemming은 이번 핵심 실험에 포함하지 않았다.
- 에이전트의 GitHub 업로드와 Kaggle 제출은 수행하지 않았다. 사용자가 제출 후 위 점수를 보고했다.

전체 수치: [실험 표](bm25_improvement_20261103.csv). 세부 원본은 runs/의 독립 run 폴더에 있다.
