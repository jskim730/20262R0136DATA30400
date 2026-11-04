# 로컬 CPU LambdaMART

현재 기본 입력은 `data/processed/`의 확정 전처리 데이터다. 먼저
`python scripts/preprocess.py`로 생성·검증한다. 원본 E5 벡터와 기존 raw 후보 캐시·학습
결과는 과거 기록으로 보존하며 새 입력과 섞어 쓰지 않는다. 새 전체 인코딩은 다음과 같다.

```bash
python scripts/encode.py --config configs/encoder_e5_large_v2.json --gpu-config configs/encoder_gpu.json --full --run-id encoder_e5_large_processed
```

현재 config는 이 run의 `encoder_artifacts.json`을 사용한다. 아래 과거 run 경로나 성능은
당시 입력 조건의 기록이며 새 전처리 데이터의 결과가 아니다. 후보 캐시와 학습 결과도
새 run으로 재생성해야 한다. 원본·이전 결과는 덮어쓰지 않는다.

AWS는 MLP head 학습에 사용하고, LambdaMART는 로컬 CPU에서 실행한다.
알고리즘은 `src/review_matching/ltr_lambdamart.py`, 전용 CLI는 `scripts/lambdamart.py`다.
`configs/ltr_lambdamart_local.json`은 31-leaf 기준선과 15-leaf ablation만 포함한다.
최대 600 trees, inner validation R@10 기준 patience 60, CPU 4 threads다.
학습 목적/feature/seed/metric은 기존 혼합 config와 동일하다.

2026-11-04 실제 실행 결과는 [전체 검증 기록](../reports/lambdamart_cpu_20261104.md)에 있다.
OOF R@10은 31-leaf 54.725%, 15-leaf 54.805%이며, 15-leaf 모델을 176 trees로
전체 재학습했다. 전체 test CSV 생성·검증을 마쳤으며 Kaggle 점수는 미측정이다.

```powershell
.venv/Scripts/python.exe -m pip install -r environment/requirements-lambdamart.txt
.venv/Scripts/python.exe scripts/lambdamart.py prepare --full --run-id ltr_train_processed
.venv/Scripts/python.exe scripts/lambdamart.py cv --cache runs/ltr_train_processed --run-id lambdamart_processed_cv

# 중단 시 완료 fold를 재사용하고 미완료 fold만 다시 학습
.venv/Scripts/python.exe scripts/lambdamart.py cv --cache runs/ltr_train_processed --resume runs/lambdamart_processed_cv

# 전체 fold 평가를 확인한 뒤 선택한 조건으로 refit
.venv/Scripts/python.exe scripts/lambdamart.py refit --cache runs/ltr_train_processed --cv-run runs/lambdamart_processed_cv --variant lambda_small --run-id lambdamart_processed_refit
.venv/Scripts/python.exe scripts/lambdamart.py prepare --dataset test_queries --full --run-id ltr_test_processed
.venv/Scripts/python.exe scripts/lambdamart.py predict --cache runs/ltr_test_processed --model-run runs/lambdamart_processed_refit --run-id lambdamart_processed_test

# 작은 JSON/NPZ 결과 파일만 Git 대상으로 공유 가능. 모델/캐시는 runs/에 유지.
.venv/Scripts/python.exe scripts/compare_ltr.py export --cv-run runs/lambdamart_processed_cv --reference reports/lambdamart_processed_reference.json
```

경로/run-id가 이미 있으면 다른 이름을 사용하거나 CV의 경우 `--resume`으로 재개한다.
최종 선택은 OOF R@10을 우선하고, 동일 점수이면 작은 모델을 선호한다.
Refit tree 수는 선택 조건의 fold별 inner-validation best tree 수의 중앙값이다.
OOF를 보고 조건을 선택한 데 따른 편향과 upstream 개발 라벨 사용은 결과 해석에 남는다.
Kaggle 점수는 별도 제출 후 확인해야 한다.

후보는 dense@1000 ∪ BM25@1000이며, 검색 공간은 모든 50,000개 상품이다.
같은 후보에서 학습하지 못하는 query는 학습 제외 수로 기록하지만 validation/OOF에서는 실패로 센다.
Fold별 ranker는 자기 outer query의 라벨을 학습이나 early stopping에 사용하지 않는다.

로컬 full train cache를 AWS로 복사하면 MLP와 같은 후보로 비교할 수 있다.
Git에는 원본/임베딩/캐시/checkpoint가 포함되지 않으므로 이 자료는 따로 옮긴다.
AWS에서 cache를 재생성한 경우 동일 candidate 배열인지 비교 도구가 확인한다.
AWS 실행은 [MLP 안내](LTR_실험과_AWS_실행.md)를 따른다.
