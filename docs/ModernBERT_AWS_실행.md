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
  --train-run runs/modernbert_train --device cuda:0 --precision float32 --batch-size 8 \
  --no-epoch-zero
```

기본 설정은 학습된 epoch 1·2를 채점한다. 과거에 복사한 config를 쓸 때도 `--no-epoch-zero`를 붙이면 같은 방식으로 진행한다. 프로젝트 학습 전 모델과의 비교를 추가하려면 `--epoch-zero`를 사용한다. LTR 합집합을 비교하려면 `--include-union`을 붙인다. `--max-test-pairs`로 테스트 채점 예산을 지정할 수 있다. 평가의 `selection.json`에는 선택용 1,000개의 OOF 및 점수 결합 결과가, `summary.json`에는 나머지 1,000개에서 기존 LambdaMART 대비 정답 순증감과 paired bootstrap 구간이 저장된다.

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

## 5. Epoch 2로 바로 Kaggle 제출 파일 만들기

`runs/modernbert_train_from_titan/`에 학습의 `execution.json`, `summary.json`, `epoch_02.pt`를 배치한다. `submit-epoch`는 Stage 1 epoch 5와 BM25의 테스트 RRF 후보를 사용하고, 지정한 체크포인트의 ModernBERT 점수로 정렬한다. 점수가 같을 때는 기존 RRF 순서를 유지한다.

```bash
python -u scripts/modernbert_finetune.py submit-epoch \
  --run-id modernbert_test_epoch2_k200 \
  --train-run runs/modernbert_train_from_titan --epoch 2 --top-k 200 \
  --device cuda:0 --precision float32 --batch-size 8
```

이전 Contriever hybrid 테스트 실행에 전체 `epoch5_ranks.npz`, `execution.json`, `summary.json`이 있으면 그 폴더를 `--test-source-run`에 지정한다. 재개할 때는 같은 명령에 `--resume`을 붙인다. Top-200은 19,858개 테스트 쿼리에서 3,971,600쌍을 채점한다. TITAN Xp의 기존 23.18 pairs/s를 적용하면 약 47시간 35분의 채점이 필요하다. 생성된 Kaggle CSV는 `runs/modernbert_test_epoch2_k200/modernbert_epoch_02_submission.csv`다.

GPU 세 개를 사용할 때는 `CUDA_VISIBLE_DEVICES`로 세 GPU를 노출하고, 새 run ID에서 `--score-gpus 0 1 2`를 붙인다. 이 번호는 노출한 GPU 순서에 따른 CUDA 번호다. `--test-source-run`을 사용하면 해당 실행의 `epoch5_ranks.npz`를 읽는다. 같은 실행에 완료된 `bm25_ranks.npz`가 있거나 호환되는 `bm25_test.npz`·`bm25_test.json`이 있으면 함께 재사용한다. 후보 행렬을 한 번 준비한 뒤 채점만 세 조각으로 나누며, 완성된 조각을 원래 테스트 쿼리 순서대로 합쳐 CSV 한 개를 만든다. 같은 GPU 순서와 옵션으로 `--resume`을 실행하면 각 조각의 저장 위치에서 이어간다.

0번 분할만 남았으면 기존 채점 프로세스가 종료된 뒤 같은 run ID로 해당 분할을 복구할 수 있다. 물리 GPU 2를 단독으로 노출하면 이 프로세스에서는 `cuda:0`으로 보인다.

```bash
GPU_UUID=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) &&
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -u scripts/modernbert_finetune.py recover-epoch-shard \
  --run-id modernbert_test_epoch2_k200_3gpu --train-run runs/modernbert_train_from_titan \
  --shard 0 --device cuda:0
```

기존 `execution.json`과 `test_candidates.npz`에서 설정과 분할을 읽는다. `modernbert_shard_recovery`의 `resume_rows`가 마지막으로 저장한 쿼리 수다. 0번 파일이 없으면 그 분할의 첫 쿼리부터 채점한다. 1번과 2번 파일은 읽기만 하며 세 분할이 모두 완료되면 같은 실행 폴더에 Kaggle CSV를 저장한다.

## 6. TITAN Xp의 GPU 1·2에서 학습 후보 채점

로컬의 `dist/modernbert_score_train_epoch_titan_patch_20261123.zip`을 TITAN의 프로젝트 루트에 올린다. 프로젝트 루트에서 압축을 풀고 tmux 세션을 연다.

```bash
unzip -o modernbert_score_train_epoch_titan_patch_20261123.zip
tmux new -s modernbert-train-score
```

학습에 사용한 `mining.npz`와 `summary.json`이 TITAN에 없다면 `dist/modernbert_mine_titan_transfer.tar`도 올린 뒤 프로젝트 루트에서 `tar -xf modernbert_mine_titan_transfer.tar -C runs`로 푼다. `--train-run`에는 1차 학습의 `execution.json`, `summary.json`, `epoch_02.pt`가 들어 있는 폴더를 지정한다. 이전 제출 채점에 사용한 Python 환경을 tmux 안에서 활성화하고, `nvidia-smi`로 물리 GPU 1·2의 점유 상태를 확인한다.

```bash
set -o pipefail
gpu1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader) &&
gpu2=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) &&
CUDA_VISIBLE_DEVICES="$gpu1,$gpu2" python -u scripts/modernbert_finetune.py score-train-epoch \
  --run-id modernbert_train_epoch2_k200_titan12 \
  --train-run runs/modernbert_train_from_titan --mining-run runs/modernbert_mine_titan \
  --epoch 2 --top-k 200 --device cpu --score-gpus 0 1 --precision float32 --batch-size 8 --offline \
  2>&1 | tee -a runs/modernbert_train_epoch2_k200_titan12.log
```

물리 GPU 1과 2가 프로세스에서 각각 `cuda:0`과 `cuda:1`로 보인다. 부모 프로세스는 CPU에서 후보를 준비하며, 각 GPU는 학습 쿼리 9,000개씩 1,809,000쌍을 채점한다. ModernBERT 원본 모델과 토크나이저가 로컬 캐시에 없으면 첫 실행에서 `--offline`을 빼서 캐시한다.

`Ctrl+B` 다음 `D`로 세션을 분리하면 SSH를 닫아도 채점이 계속된다. 다시 붙으려면 `tmux attach -t modernbert-train-score`, 로그만 보려면 프로젝트 루트에서 `tail -f runs/modernbert_train_epoch2_k200_titan12.log`를 실행한다. 채점이 중단됐다면 같은 명령에서 `--offline` 뒤에 `--resume`을 추가한다. 분할별로 저장된 마지막 쿼리 다음 행부터 이어가며, 두 분할이 끝나면 기존 마이닝의 쿼리 순서로 병합한다.

`runs/modernbert_train_epoch2_k200_titan12/`의 `train_candidates.npz`에 query·catalog ID와 후보 행렬이, `train_epoch_02_logits.npz`에 같은 순서의 FP32 `scores`가 저장된다. 두 행렬의 shape은 `[18000, 201]`이다. 0번 열은 정답이고 1~200번 열은 RRF 오답이다. 오답별 margin은 `scores[:, 1:] - scores[:, :1]`으로 구한다. `summary.json`에서 완료 상태와 두 파일의 해시를 확인할 수 있다.

## 7. Epoch 2에서 초기화하는 hard negative 2차 학습

첫 실험은 1 epoch, 학습률 `5e-6`, 정답 1개와 오답 7개, 업데이트당 16개 쿼리로 진행한다. 18,000개 쿼리는 1,125 optimizer updates와 144,000 리뷰–상품 쌍에 해당한다. 새 optimizer와 scheduler를 초기화하고, 표본 추출과 쿼리 순서의 seed에는 1차 다음 epoch 번호인 3을 사용한다.

`dist/modernbert_stage2_top7_package_20261124.zip`에는 업데이트된 모듈과 검증된 Top-7 오답 캐시가 들어 있다. 기존 프로젝트의 루트에 풀면 된다. 1차 학습 폴더의 `execution.json`, `summary.json`, `epoch_02.pt`를 그대로 사용한다. 로컬 캐시에서 재추출할 때는 아래 명령을 사용한다.

```bash
python -u scripts/modernbert_finetune.py prepare-hard-negatives \
  --run-id modernbert_stage2_hard_top7_20261124 \
  --score-run runs/modernbert_train_epoch2_k200_titan12 --device cpu --offline
```

학습 머신에서 기존 CUDA 환경을 활성화한 뒤 아래 명령을 실행한다. `BASE_RUN`은 1차 학습 폴더다. AWS에서 학습한 원래 폴더가 `runs/modernbert_train`이면 그대로 사용한다. 아래 예시는 BF16을 지원하는 GPU 기준이며 TITAN Xp에서는 FP32를 사용한다.

```bash
unzip -o modernbert_stage2_top7_package_20261124.zip
tmux new -s modernbert-stage2
```

```bash
set -o pipefail
BASE_RUN=runs/modernbert_train

python -u scripts/modernbert_finetune.py train --run-id modernbert_stage2_ce_top7_e1 \
  --init-train-run "$BASE_RUN" --init-epoch 2 \
  --hard-negative-run runs/modernbert_stage2_hard_top7_20261124 \
  --epochs 1 --learning-rate 5e-6 --auto-microbatch --precision bfloat16 \
  --device cuda:0 --offline 2>&1 | tee -a runs/modernbert_stage2_ce_top7_e1.log
```

대조군은 같은 체크포인트와 optimizer 설정에서 기존 RRF 구간 샘플링을 적용한다. 두 실험에서 같은 microbatch를 쓰도록 hard negative run의 자동 보정값을 읽는다. `MINING_RUN`에는 1차에서 사용한 캐시 폴더를 지정한다.

```bash
MINING_RUN=runs/modernbert_mine_titan
MICRO=$(python -c 'import json; print(json.load(open("runs/modernbert_stage2_ce_top7_e1/microbatch_calibration.json"))["microbatch_queries"])')

python -u scripts/modernbert_finetune.py train --run-id modernbert_stage2_rrf_control_e1 \
  --init-train-run "$BASE_RUN" --init-epoch 2 --mining-run "$MINING_RUN" \
  --epochs 1 --learning-rate 5e-6 --microbatch-queries "$MICRO" --precision bfloat16 \
  --device cuda:0 --offline 2>&1 | tee -a runs/modernbert_stage2_rrf_control_e1.log
```

중단된 학습은 같은 명령의 `--offline` 뒤에 `--resume`을 추가한다. 두 2차 run 모두 첫 산출물의 이름은 `epoch_01.pt`다. 학습이 끝나면 각 run의 `execution.json`, `summary.json`, `epoch_01.pt`를 평가 머신에 둔다. `dist/modernbert_stage2_dev_rrf_patch_20261125.zip`을 평가 머신의 프로젝트 루트에 풀면 패치와 고정 개발 RRF Top-200 후보를 함께 설치한다. 아래 명령은 이 후보 파일을 직접 사용한다.

```bash
python -u scripts/modernbert_finetune.py compare-epochs --run-id modernbert_stage2_dev_select \
  --train-run "$BASE_RUN" --epoch 2 \
  --compare-run runs/modernbert_stage2_rrf_control_e1 \
  --compare-run runs/modernbert_stage2_ce_top7_e1 --compare-epoch 1 \
  --dev-candidates runs/modernbert_dev_rrf_top200_20261125 \
  --top-k 200 --dev-split select --precision float32 --batch-size 8 --device cuda:0 --offline
```

선택용 1,000개에서 실제 RRF Top-200을 고정하고 각 체크포인트의 순수 ModernBERT 점수를 비교한다. `summary.json`에서 두 2차 모델 간 쌍별 Recall@10 차이와 초기 11–30위 쿼리의 회복 수를 확인한다. 배포할 체크포인트를 고른 뒤 확인용으로 한 번 비교하려면 새 `--run-id`에 `--dev-split confirm`을 지정한다. 1 epoch 이후 추가 학습이 필요하면 선택용 결과를 기준으로 결정한다. 같은 오답 캐시로 한 번 더 학습할 때는 별도 run에서 2차 체크포인트를 `--init-train-run`으로 지정하고 `--init-epoch 1`을 사용하면 다음 sampling epoch부터 이어지며 optimizer는 새로 초기화된다.

## 8. Hard negative 2차 체크포인트로 Kaggle CSV 생성

평가에 사용한 `runs/modernbert_stage2_titan_ce_top7_e1/epoch_01.pt`를 사용한다. `dist/modernbert_stage2_test_titan12_patch_20261125.zip`을 기존 프로젝트 루트에 풀고 tmux에서 실행한다. `--test-candidate-run`에는 기존 Epoch 2의 완료된 제출 폴더를 지정한다. 이 폴더에는 `test_candidates.npz`, `execution.json`, `summary.json`이 필요하다.

```bash
set -o pipefail
RRF_RUN=runs/modernbert_test_epoch2_k200_3gpu
RUN=modernbert_stage2_titan_ce_top7_test_k200_gpu12

gpu1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader) &&
gpu2=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) &&
CUDA_VISIBLE_DEVICES="$gpu1,$gpu2" python -u scripts/modernbert_finetune.py submit-epoch \
  --config configs/modernbert_stage2_titan.json --run-id "$RUN" \
  --train-run runs/modernbert_stage2_titan_ce_top7_e1 --epoch 1 \
  --test-candidate-run "$RRF_RUN" --top-k 200 \
  --device cpu --score-gpus 0 1 --precision float32 --batch-size 8 --offline \
  2>&1 | tee -a "runs/$RUN.log"
```

부모 프로세스는 기존 후보의 해시와 쿼리·카탈로그 순서를 검증한다. 물리 GPU 1·2의 워커가 각각 9,929개 쿼리를 채점하고 원래 테스트 쿼리 순서로 병합한다. 중단 후에는 같은 명령에 `--resume`을 추가한다. 완료한 CSV는 `runs/$RUN/modernbert_epoch_01_submission.csv`다.
