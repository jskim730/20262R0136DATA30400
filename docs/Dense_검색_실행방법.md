# Frozen E5 검색 방식 비교

## 전처리 E5-large의 mean/max/top2/top3 비교

검증한 `runs/encoder_e5_large_processed/`를 고정하고 다음 명령을 사용한다.

```bash
python scripts/dense.py --config configs/dense_e5_large_aggregations.json --limit 32 --run-id dense_e5_large_smoke_new
python scripts/dense.py --config configs/dense_e5_large_aggregations.json --full --run-id dense_e5_large_full_new
```

각 run ID는 새 이름을 사용한다. 상품 50,000개 전체에 CPU FP32 exact search를 수행하며
쿼리별 개별 리뷰 5개 cosine 점수에서 상품마다 max/top2/top3를 계산한다.
mean은 보조 정규화 평균 벡터를 사용한다. 20,000개 개발 쿼리 전체와 기존 seed-42
screening 4,000개에 Recall@1/5/10/100/500/1000, MRR@10을 기록한다.
같은 전처리 데이터의 BM25를 참조한다. Screening은 전체에 포함되며 독립 holdout이 아니다.
기존 네 방식 config와 scorer는 보존하고, top3가 요청되면 기존 top-m 함수를 추가 호출한다.
encoder 재학습/재인코딩이나 제출 생성은 이 명령의 범위에 없다.

2026-11-05 전체 개발 실행과 재검증을 완료했다. R@10은 Top-2 49.105%, Top-3 48.725%,
Max 45.160%, Mean 43.435%다. [상세 보고서](../reports/dense_e5_large_20261105.md)에
후보 포함률·paired 비교·검증 결과를 보존했다. Top-2/Top-3 차이의 구간은 0을 포함하며
이 수치를 독립 holdout이나 Kaggle 점수로 해석하지 않는다.

아래 `dense_four_methods.json` 설명은 기존 mean/max/top2/medoid 비교 경로다.

현재 기본 입력은 `data/processed/`의 확정 전처리 데이터다. 먼저
`python scripts/preprocess.py`로 생성·검증한다. 원본 E5 벡터와 기존 raw 후보 캐시·학습
결과는 과거 기록으로 보존하며 새 입력과 섞어 쓰지 않는다. 새 전체 인코딩은 다음과 같다.

```bash
python scripts/encode.py --config configs/encoder_e5_large_v2.json --gpu-config configs/encoder_gpu.json --full --run-id encoder_e5_large_processed
```

현재 config는 이 run의 `encoder_artifacts.json`을 사용한다. 아래 과거 run 경로나 성능은
당시 입력 조건의 기록이며 새 전처리 데이터의 결과가 아니다. 후보 캐시와 학습 결과도
새 run으로 재생성해야 한다. 원본·이전 결과는 덮어쓰지 않는다.

새 기본 config는 전처리 E5-large 임베딩을 사용한다. 아래 검색기는 평균 벡터, 리뷰별 Max, 리뷰별 Top-2 평균,
대표 리뷰(medoid)를 비교한다. CPU float32 exact search로 전체 50,000개 상품을
검색한다. ANN, 새 인코딩, 학습, 테스트 예측 생성은 이 실행의 범위에 없다.

## 입력과 재현

현재 `configs/dense_four_methods.json`은 다음 산출물을 참조한다. E5-large run은 먼저 생성해야 한다.

- `runs/encoder_e5_large_processed/`: 상품 `[50000,1024]`,
  리뷰 `[20000,5,1024]`, 보조 정규화 평균 쿼리 `[20000,1024]` 및 원본 순서의 ID.
- `runs/encoder_e5_large_processed/encoder_artifacts.json`: 새 전처리 벡터의 SHA-256.
- `runs/bm25_v3_fixed_20261104_full/`: 현재 전처리 JSON과 내용/순서가 동일한 BM25 결과.
- `runs/bm25_tune_20261103_v1/screen_query_ids.json`: 기존 seed 42의 4,000개 쿼리.

현재 실행은 이 산출물과 제공 원본 7개가 있어야 한다. 새 clone만으로 임베딩을
다시 생성하는 최종 재현 pipeline은 아니며, 이 config는 기존 실행의 비교용이다.
다른 encoder run을 사용할 때는 원본 config를 덮어쓰지 말고 새 config에 provenance와
해시 manifest를 지정한다. Python 환경에는 NumPy와 CPU 동작 가능한 PyTorch가 필요하다.
실제 검증 환경은 NumPy 2.5.4, PyTorch 2.6.0+cpu다.

```powershell
& .\.venv\Scripts\python.exe scripts/dense.py --limit 32
& .\.venv\Scripts\python.exe scripts/dense.py --full
```

경로는 프로젝트 루트 기준이다. Notebook에서도 같은 interpreter로 위 CLI를 실행하거나
`review_matching.dense_experiment.run_dense()`를 호출한다. 공유 구현은 `src/review_matching/`에 있다.
기본 run ID는 매번 새로 만들며, 명시한 `--run-id`가 존재하면 덮어쓰지 않고 실패한다.

## 점수와 tensor 흐름

- 모든 입력 벡터가 float32·finite·unit norm인지 검증한다. 저장된 평균 쿼리가
  개별 리뷰의 정규화 평균과 일치하는지 확인하며, 검색 시 벡터를 다시 보정하지 않는다.
- `[B,5,D]` 리뷰와 `[B,D]` 평균 쿼리로 `[B,6,50000]` 내적을 한 번 계산한다.
- **mean**: 저장된 정규화 평균 쿼리와 상품의 내적.
- **max**: 상품별 리뷰 점수 5개 중 최대.
- **top2**: 상품별 상위 리뷰 2개의 점수 평균. 상위 리뷰 선택은 상품마다 다르다.
- **medoid**: 다른 네 리뷰와 평균 cosine이 가장 높은 리뷰 하나를 쿼리별로 선택한다.
  이 선택에 상품이나 정답 라벨은 사용하지 않는다. 동률이면 앞선 리뷰를 사용한다.
- 모든 상품을 점수화한 다음 정렬한다. 점수 동률은 원본 catalog 순서로 처리한다.
- 정답 순위는 전체 50,000개에서 직접 계산한다. top-1000 후보에 없는 정답도 순위를 보존한다.

단순 리뷰 점수 평균은 정규화 평균 벡터와 동일한 순위를 내므로 별도 방법에 포함하지 않는다.
연산 공유로 시간을 줄였으므로 기록된 전체 검색 시간을 방법별 독립 latency로 해석하지 않는다.

## 평가와 진단

`--full`은 고정 4,000개를 먼저 계산한 뒤 나머지 16,000개를 계산한다. 중복 검색 없이
screen과 전체 20,000개의 결과를 각각 남긴다. 후보 공간은 두 경우 모두 전체 카탈로그다.
4,000개는 전체에 포함되며 독립 holdout이 아니다. 라벨은 평가에만 사용하고 가중치를 학습하지 않는다.

- Recall@1/5/10/100/500/1000, MRR@10.
- 평균 방식 및 기존 BM25 대비 새 적중·새 실패·동시 적중·동시 실패.
- 쿼리별 Recall@10 차이의 paired bootstrap 95% 구간: seed 42, 10,000회.
  이것은 개발 쿼리의 변동성으로 방법 선택 편향을 보정하지 않는다.
- **Any-review oracle**: 리뷰별로 정답 순위를 계산한 뒤 가장 좋은 순위를 사용한다.
  단일 리뷰 선택의 진단용 상한이며 실제 선택법이나 top-10 제출 결과가 아니다.
- 리뷰 위치별 Recall@10, medoid 선택 위치 분포, BM25/mean top-10 후보 겹침.

## 보존 파일

`runs/<run_id>/`에 다음을 저장한다.

- `config.json`, `runtime.json`, `summary.json`, 실행 코드 snapshot과 해시.
- `catalog_ids.json`, `query_ids.json`, `gold_indices.npy`, full 실행의 고정 screen ID.
- 방법별 `top_indices.npy`/`top_scores.npy` `[N,1000]`, `gold_ranks.npy` `[N]`.
- `individual_review_gold_ranks.npy` `[N,5]`, `medoid_review_indices.npy` `[N]`.
- `per_query.csv`, `metrics.csv`, `report.md`.

후보는 모든 행에 대해 범위·유일성·finite·내림차순·동률 순서·정답 순위 일치를 검사한다.
중단/실패한 run은 상태와 부분 파일을 보존한다. 자동 재개는 없으며 새 run ID로 재실행한다.
원본 리뷰나 상품 본문은 로그·CSV·보고서에 쓰지 않는다.

합성 검사:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -p test_dense.py -v
```

## 선택한 Top-2의 테스트 제출 파일

개발 평가에서 선택한 방식은 `configs/dense_top2_submission.json`에 별도로 기록했다.
선택 run의 summary 해시와 점수 계산 코드 해시를 고정하고, 동일 encoder의 테스트 벡터를 사용한다.

```powershell
& .\.venv\Scripts\python.exe scripts/submit_dense.py --limit 32
& .\.venv\Scripts\python.exe scripts/submit_dense.py --full
```

이 단계는 기존 `score_batch()`와 동일한 CPU float32 exact search를 사용한다.
학습 쿼리 32개의 top-10 후보·점수를 기존 개발 결과와 완전히 일치하는지 재검증한 뒤
테스트의 모든 쿼리를 검색한다. 학습 라벨은 제출 점수 계산에 사용하지 않는다.
추가 모델 학습이나 재인코딩은 없다.

전체 실행의 `runs/<run_id>/dense_top2_submission.csv`가 Kaggle에 올릴 파일이다.
제한 실행의 `dense_top2_preview.csv`는 일부 쿼리만 포함하므로 제출용이 아니다.
전체 CSV는 `query_id,item_id_1,...,item_id_10`의 11개 컬럼이며,
테스트 쿼리 19,858개를 원본 순서대로 유지하고 행마다 서로 다른 상품 10개를 기록한다.
완성 CSV를 기존 validator로 확인하고, top-10 배열·입력 해시·설정·코드 snapshot을 함께 저장한다.
실제 업로드는 사용자가 진행하며, `summary.json`의 Kaggle 점수는 제출 결과를 받기 전까지 null이다.

## Top-3 외부 비교 후보

[Top-m 후속 비교](../reports/dense_topm_20261104.md)의 Top-3 조건은 별도 config로 실행한다.

```powershell
& .\.venv\Scripts\python.exe scripts/submit_dense.py --config configs/dense_top3_submission.json --full
```

이 실행은 `dense_top3_submission.csv`를 생성한다. 모델·상품 표현·쿼리별 리뷰 5개는 같고,
상품별 상위 리뷰 점수를 3개 평균하는 부분만 다르다. 선택 run의 summary 및 aggregator 코드
해시를 검증하고 학습 쿼리 32개의 후보·점수 재현을 확인한다.
기존 Top-2 config·CSV·사용자 보고 Kaggle 점수는 보존한다.
