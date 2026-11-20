# Contriever 리뷰 집계 선택과 Kaggle 제출

Frozen Contriever와 1차 학습 MaxSim epoch 5·8에 대해, 상품별 리뷰 점수 5개의 Top-2 평균, Top-3 평균, 최댓값, 전체 평균을 비교한다. Frozen은 리뷰와 상품의 평균 임베딩 내적을 사용한다. MaxSim은 학습 때와 같은 토큰 점수로 리뷰별 점수를 만든다. 네 집계가 각 모델의 리뷰별 점수를 공유한다.

라벨 쿼리 20,000개 각각을 상품 50,000개 전체와 비교한다. Recall@10이 가장 높은 모델과 집계를 고르고, 동률은 MRR@10과 설정 파일 순서로 해결한다. 20,000개에 파인튜닝에 사용한 18,000개가 포함되므로, 당시 validation 2,000개의 지표를 별도 열에 저장한다. 선정한 설정을 테스트 쿼리 19,858개와 전체 카탈로그에 적용한다.

## 로컬 실행

가중치 캐시가 있는 프로젝트 루트에서 실행한다.

```powershell
$env:HF_HUB_OFFLINE = '1'
& .\.venv\Scripts\python.exe -u scripts/contriever_aggregation.py --device cpu --run-id contriever_aggregation_20261116
```

중단 시 같은 명령에 `--resume`을 추가한다. 이미 저장된 카탈로그 벡터와 완료한 쿼리 순위를 재사용한다. CPU MaxSim은 FP32 토큰 캐시를 디스크에 기록하고 길이순으로 묶어 padding 연산을 줄인다. 모든 상품을 채점한 뒤 원래 카탈로그 순서로 복원해 동점 순위를 계산한다.

`runs/contriever_aggregation_20261116/`에 다음 결과가 생성된다.

- `development_metrics.json`에는 완료된 모델의 네 집계에 대한 전체 20,000개와 validation 2,000개 지표가 들어간다.
- `selection.json`에는 최종 모델과 집계가 들어간다.
- `contriever_<model>_<aggregation>_submission.csv`에는 테스트 쿼리별 고유 상품 ID 10개가 들어간다.
- `summary.json`에는 전체 완료 상태, 선정 결과, CSV 형식 및 해시 검증 결과가 들어간다.
