# SageMaker에서 ModernBERT를 학습하고 TITAN Xp에서 평가

SageMaker JupyterLab Terminal에서 프로젝트 루트로 이동해 실행한다. 공통 진입점은 `scripts/modernbert_finetune.py`다. [실험 설계](ModernBERT_AWS_파인튜닝_설계.md)

## 1. AWS 입력과 환경

- 원본 7개를 `data/source_manifest.json`의 경로에 배치하고, `data/processed/contriever/`의 manifest 및 JSON을 함께 배치한다.
- `runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz`를 둔다. 준비해 둔 본학습용 `mine` 산출물이 있으면 함께 옮겨 재사용한다.
- CUDA PyTorch가 설치된 커널을 사용한다. 패키지는 활성화한 환경에 설치한다.

```bash
python -m pip install -r environment/requirements-lora.txt \
  -r environment/requirements-lambdamart.txt -r environment/requirements-review-memory.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()'
nvidia-smi
```

첫 실행에서 공개 ModernBERT와 Contriever 가중치를 내려받는다. 이미 받은 캐시를 사용할 때는 `--offline`을 붙인다. `--contriever-cache-dir`은 별도 Contriever 캐시 경로가 있을 때 사용한다.

## 2. AWS에서 마이닝과 학습

호환되는 본학습용 mining run이 있으면 두 번째 명령부터 실행하고 `--mining-run`에 해당 경로를 지정한다.

```bash
python -u scripts/modernbert_finetune.py mine --run-id modernbert_mine
python -u scripts/modernbert_finetune.py train --run-id modernbert_train \
  --mining-run runs/modernbert_mine --auto-microbatch
```

`mine`은 각 소스의 Top-501에서 쿼리 자신의 정답을 제거해 Top-500 RRF를 만든다. 전체 카탈로그의 검색 시간을 먼저 추정하려면 `mine --mine-limit 64 --run-id modernbert_mine_pilot`을 사용한다. `summary.json`의 `profile_this_invocation`에 MaxSim 준비·검색과 BM25 시간이 들어 있다.

`--auto-microbatch`는 개발 평가 없이 학습 쿼리만 사용한다. 한 번의 최대 길이 메모리 시험과 워밍업 이후, 설정당 2 updates의 실측 처리량으로 microbatch 1·2·4·8·16 queries 중 선택한다. 가용 메모리의 90%를 상한으로 두고 그 안에서 가장 빠른 값을 고른다. BF16과 optimizer update당 16 queries는 유지한다. 선택 결과와 각 시험의 VRAM·처리량은 `microbatch_calibration.json`에 저장된다. 고정 microbatch가 필요하면 `--microbatch-queries`를 사용한다. [자동 선택 설정](../configs/modernbert_finetune.json)

학습은 각 epoch의 가중치·해시를 저장하고 종료한다. 중단된 학습은 같은 명령에 `--resume`을 붙이면 저장한 microbatch로 optimizer update 경계부터 재개한다.

## 3. TITAN Xp에서 개발 평가

학습 run의 `execution.json`, `summary.json`, `epoch_01.pt`, `epoch_02.pt`를 TITAN 쪽 프로젝트의 `runs/modernbert_train/`에 복사한다. TITAN 쪽에는 프로젝트 코드·원본·전처리 입력과 `contriever_maxsim_chunk8_eval16_epoch8.tar.gz`, `contriever_stage2_round1_stopped.tar.gz`, `contriever_hybrid_validation_20261117/`가 필요하다.

```bash
python -u scripts/modernbert_finetune.py evaluate --run-id modernbert_dev_titan \
  --train-run runs/modernbert_train --device cuda:0 --precision float32 --batch-size 8
```

LTR 합집합을 비교하려면 `--include-union`을 붙인다. `--max-test-pairs`로 테스트 채점 예산을 지정할 수 있다. 평가의 `selection.json`에는 선택용 1,000개의 OOF 및 점수 결합 결과가, `summary.json`에는 나머지 1,000개에서 기존 LambdaMART 대비 정답 순증감과 paired bootstrap 구간이 저장된다.

개발 채점 처리량과 epoch 0 parity를 별도로 검증하려면 TITAN에서 `benchmark` 명령을 FP32로 실행한다. 교차 GPU FP32 기준 점수가 있다면 `--reference-scores path.npz`로 동일한 `query_ids`, `rows`, `scores`를 가져올 수 있다. 마이닝·평가·제출이 중단되면 같은 명령에 `--resume`을 붙인다. 새 설정을 시험할 때는 새 run ID를 사용한다.

## 4. 테스트 CSV와 원시 점수

개발 확인 결과의 `confirmation.improves_over_lambda`를 확인하고 평가와 같은 정밀도로 최종 산출물을 생성한다. 제출 단계에는 `runs/contriever_hybrid_kaggle_assets_20261117/`의 `lambda_fit.json`과 Stage 2 가중치가 필요하다. 같은 디렉터리에 검증된 `bm25_test.npz`와 `bm25_test.json`이 있으면 테스트 BM25를 재사용한다. [기존 테스트 자산](../configs/contriever_hybrid_kaggle.json)

```bash
python -u scripts/modernbert_finetune.py submit --run-id modernbert_test \
  --train-run runs/modernbert_train --eval-run runs/modernbert_dev_titan --precision float32 --batch-size 8
```

이전에 `--variant both`로 완료한 호환 Contriever hybrid 실행에 세 MaxSim 점수 캐시가 모두 있으면 `--test-source-run runs/<기존_run_id>`로 재사용한다. 기존 캐시를 사용하려면 실행 설정, 체크포인트와 입력 해시가 맞아야 한다. 선택한 깊이는 같은 Stage 1 epoch 5·BM25 Top-500 소스에서 계산한다.

결과는 `runs/modernbert_test/`에 저장된다.

- `modernbert_submission.csv`에는 테스트 행 순서에 맞춘 고유 상품 ID 10개가 들어 있다.
- `test_scores.npz`에는 query와 catalog ID 목록, 후보 행, FP32 raw logit, RRF·LambdaMART 점수와 16개 기존 특성이 포함된다. 합집합은 `offsets`로 조회하고 고정 깊이는 `[19_858,K]` 행렬로 조회한다.
- `execution.json`과 `summary.json`에는 선택한 설정, 초기 모델 revision, 데이터·소스·체크포인트 및 결과 해시가 기록된다.
