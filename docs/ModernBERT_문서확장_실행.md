# 문서 확장 CE 실행

[실험 설계](문서확장_CE_실험_설계.md)의 지도 학습 경로다. 명령은 프로젝트 루트에서 실행한다. AWS SageMaker L4는 BF16 학습, TITAN은 FP32 대량 채점을 담당한다.

## Contriever Stage 2 RRF로 D_new 평가

`dist/docexp_titan_stage2_rrf_20261127.zip`에는 코드, 기존 dev 분할과 겹침 마스크, Stage 2 가중치, 새 5-review 후보 2,000×200개가 들어 있다. RRF는 기존 epoch 5, BM25, Stage 2 epoch 4에 각각 0.50, 0.20, 0.30을 적용하고 상수는 60이다. 5-review 후보에 정답이 1,905개 포함된다. 3-review 후보는 같은 리뷰 분할로 TITAN에서 처음 한 번만 생성한다.

TITAN의 새 작업 디렉터리에서 ZIP을 풀고 기존 B0 작업 디렉터리의 입력과 캐시를 연결한다. B0 작업 디렉터리의 위치가 다르면 `BASE`를 조정한다. 해당 입력을 기존 위치에서 읽을 수 없다면 새 프로젝트 루트에서 `modernbert_aws_inputs.tar.gz`를 풀어도 된다.

```bash
unzip docexp_titan_stage2_rrf_20261127.zip
cd 20262R0136DATA30400
BASE="$HOME/aiku/cont/modernbert_titan_zip/20262R0136DATA30400"
ln -s "$BASE/data/raw" data/raw
ln -s "$BASE/data/processed/contriever" data/processed/contriever
ln -s "$BASE/reference" reference
ln -s "$BASE/runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz" runs/
if [[ -d "$BASE/cache/huggingface" ]]; then
    ln -s "$BASE/cache/huggingface" cache/huggingface
fi
conda activate contriever-maxsim
nvidia-smi
```

아래는 물리 GPU 1·2가 비어 있을 때의 예시다. `prepare`는 AWS 학습 중에도 실행할 수 있다. 리뷰 3개로 epoch 5 MaxSim, BM25, Stage 2 MaxSim을 검색하고 기존 ModernBERT epoch 2의 3-review와 5-review 점수를 만든다.

```bash
export CUDA_VISIBLE_DEVICES=1,2
export B0_RUN="$BASE/runs/modernbert_train_from_titan"
bash scripts/docexp_stage2_titan.sh prepare
```

AWS 학습 완료 후 아래의 기존 체크포인트 전달 절차로 만든 tar를 TITAN으로 옮긴다. AWS에서 출력한 SHA-256을 대조한 뒤 프로젝트 루트에서 tar를 풀고 평가를 시작한다. `evaluate`는 준비 결과를 재사용한다. 처음부터 실행하면 준비 단계도 수행한다.

```bash
tar -xzf ../docexp_d_new_checkpoints.tar.gz
bash scripts/docexp_stage2_titan.sh evaluate
```

스크립트는 완료된 D_new의 epoch 2 이후 체크포인트를 fit에서 비교하고, 선택된 체크포인트의 3-review assessment와 5-review 진단을 실행한다. B0와 D_new에 같은 Stage 2 RRF 후보를 준다. 결과는 `runs/docexp_s2rrf_assessment/summary.json`의 `rates["0.45"]` 및 `five_review`에 있고, 각 섹션에 후보 Recall@200과 CE 성능이 함께 남는다. 5-review baseline도 이 새 후보에서 채점한다.

중단되면 같은 명령과 GPU 노출 순서로 재개한다. 가중치 캐시가 준비되어 있으면 `OFFLINE=1`을 붙일 수 있다. 체크포인트가 다른 경로에 있다면 `D_NEW_RUN`을 지정하고, GPU 한 장으로 실행할 때는 해당 GPU만 노출한 뒤 `SCORE_GPUS=0`을 지정한다. 별도 GPU나 모델로 새 평가를 시작할 때는 `RUN_PREFIX`를 바꾼다. 이 경로는 라벨이 있는 dev 평가용이다.

## D_new 먼저 평가하기

`select --d-only`는 D_new 체크포인트를 fit 절반에서 고르고, 기존 epoch 2 기준과 비교하는 경로다. 3-review assessment와 5-review 진단을 모두 실행한다. 결과의 `comparison_mode=d_only`는 기존 시스템 대비 변화로 해석한다. 이후 C_new를 추가하면 같은 D_new 채점 파일로 동일 초기화·학습량의 대조 실험을 할 수 있다.

### 1. 로컬에서 올릴 파일 준비

- 이 버전의 **코드 ZIP 하나**를 AWS와 TITAN에 공통으로 사용한다. 필요하면 PowerShell에서 프로젝트 루트로 이동한 뒤 `.venv\Scripts\python.exe scripts/package_for_aws.py`로 갱신한다.
- **AWS 업로드**에는 코드 ZIP, `dist/modernbert_aws_inputs.tar.gz`, `dist/modernbert_mine_titan_transfer.tar`가 필요하다. 입력 tar에는 원본·Contriever 전처리·Stage 1 체크포인트, mining tar에는 기존 RRF 음성 후보가 들어 있다.
- **TITAN 업로드**에는 동일 코드 ZIP, `modernbert_aws_inputs.tar.gz`, `dist/docexp_titan_dev_inputs_20261127.zip`이 필요하다. dev ZIP에는 3-review 및 5-review RRF 후보·baseline 점수·영수증이 들어 있다. 기존 TITAN 작업 폴더의 B0 `epoch_02.pt`와 두 영수증은 그 위치에서 읽는다.

### 2. AWS SageMaker L4에서 D_new 본학습

JupyterLab Terminal에서 세 파일을 올린 디렉터리로 이동한다. `CODE_ZIP`에 실제 파일명을 입력한다.

```bash
set -e
set -o pipefail
CODE_ZIP='review_matching_code_여기에_실제_파일명.zip'
unzip "$CODE_ZIP"
cd 20262R0136DATA30400
tar -xzf ../modernbert_aws_inputs.tar.gz
tar -xf ../modernbert_mine_titan_transfer.tar -C runs

nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()'
python -m pip install -r environment/requirements-lora.txt \
  -r environment/requirements-lambdamart.txt \
  -r environment/requirements-review-memory.txt

python -u scripts/modernbert_document_expansion.py train \
  --arm D_new --epochs 3 --device cuda:0 --precision bfloat16 --auto-microbatch \
  --run-id docexp_d_new 2>&1 | tee -a runs/docexp_d_new.log
```

D_new는 공개 체크포인트에서 시작한다. 첫 실행에서는 캐시가 없을 수 있으므로 위 명령처럼 실행한다. 선택된 microbatch와 VRAM·처리량은 `runs/docexp_d_new/microbatch_calibration.json`에 기록된다. 중단되면 같은 환경에서 원래 학습 명령에 `--resume`을 추가한다. 학습 완료 후 전달용 tar를 만든다.

```bash
python -m json.tool runs/docexp_d_new/microbatch_calibration.json
tar -czf ../docexp_d_new_checkpoints.tar.gz \
  runs/docexp_d_new/execution.json \
  runs/docexp_d_new/summary.json \
  runs/docexp_d_new/epoch_01.pt \
  runs/docexp_d_new/epoch_02.pt \
  runs/docexp_d_new/epoch_03.pt
sha256sum ../docexp_d_new_checkpoints.tar.gz
```

JupyterLab 파일 목록에서 체크포인트 tar를 내려받아 TITAN으로 옮긴다. 이어서 TITAN에서 AWS가 표시한 tar SHA-256과 대조한다.

### 3. TITAN에서 fit → assessment와 5-review 진단

TITAN의 전용 작업 디렉터리에 코드 ZIP, AWS 입력 tar, dev ZIP, D_new 체크포인트 tar를 둔다. 기존 채점 환경을 활성화한다.

```bash
set -e
set -o pipefail
CODE_ZIP='review_matching_code_여기에_실제_파일명.zip'
unzip "$CODE_ZIP"
cd 20262R0136DATA30400
tar -xzf ../modernbert_aws_inputs.tar.gz
unzip ../docexp_titan_dev_inputs_20261127.zip
sha256sum ../docexp_d_new_checkpoints.tar.gz
tar -xzf ../docexp_d_new_checkpoints.tar.gz

conda activate contriever-maxsim
nvidia-smi
```

아래 명령은 물리 GPU 1·2가 비어 있는 경우다. 다른 GPU를 쓰려면 물리 번호를 바꾼다. 나중에 같은 score run을 재개하면 처음과 같은 GPU 노출 순서 및 옵션을 쓰고 `--resume`을 붙인다. TITAN 환경에 공개 ModernBERT 캐시가 있으면 점수 명령에 `--offline`을 추가할 수 있다.

```bash
GPU1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
GPU2=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$GPU1,$GPU2"

for EPOCH in 2 3; do
  python -u scripts/modernbert_document_expansion.py score --kind probe --half fit \
    --train-run runs/docexp_d_new --epoch "$EPOCH" --score-gpus 0 1 --precision float32 \
    --run-id "docexp_d_fit_e$EPOCH" 2>&1 | tee -a "runs/docexp_d_fit_e$EPOCH.log"
done

python scripts/modernbert_document_expansion.py select --d-only \
  --fit-run runs/docexp_d_fit_e2 --fit-run runs/docexp_d_fit_e3 \
  --run-id docexp_d_only_selection

D_EPOCH=$(python -c 'import json; print(json.load(open("runs/docexp_d_only_selection/summary.json"))["selected_fused"]["D_new"]["epoch"])')
B0_RUN="$HOME/aiku/cont/modernbert_titan_zip/20262R0136DATA30400/runs/modernbert_train_from_titan"

python -u scripts/modernbert_document_expansion.py score --kind probe --half assessment \
  --train-run runs/docexp_d_new --epoch "$D_EPOCH" --score-gpus 0 1 --precision float32 \
  --run-id docexp_d_assess 2>&1 | tee -a runs/docexp_d_assess.log

python -u scripts/modernbert_document_expansion.py score --kind five \
  --train-run "$B0_RUN" --epoch 2 --score-gpus 0 1 --precision float32 \
  --run-id docexp_b0_five 2>&1 | tee -a runs/docexp_b0_five.log

python -u scripts/modernbert_document_expansion.py score --kind five \
  --train-run runs/docexp_d_new --epoch "$D_EPOCH" --score-gpus 0 1 --precision float32 \
  --run-id docexp_d_five 2>&1 | tee -a runs/docexp_d_five.log

python scripts/modernbert_document_expansion.py assess \
  --selection runs/docexp_d_only_selection \
  --assessment-run D_new=runs/docexp_d_assess \
  --five-run B0=runs/docexp_b0_five --five-run D_new=runs/docexp_d_five \
  --run-id docexp_d_only_assessment
```

`B0_RUN`은 실제 기존 `epoch_02.pt`, `execution.json`, `summary.json` 위치로 조정한다. 3-review B0는 dev ZIP에 저장된 점수를 재사용한다. 기존 5-review B0 캐시는 1,000개 질의만 덮으므로 위 명령으로 전체 2,000개를 채점한다.

```bash
python - <<'PY'
import json

with open("runs/docexp_d_only_assessment/summary.json") as f:
    report = json.load(f)
primary = report["rates"]["0.45"]["comparisons"]
print("comparison:", report["comparison_mode"], "status:", report["status"])
print("3-review D_new + F vs B0 + F:", primary["D_new_vs_B0"])
print("5-review D_new + F vs B0 + F:", report["five_review"]["comparisons"]["D_new_vs_B0"]["overall"])
PY
```

`D_new_vs_B0`의 전체와 `no_overlap` 차이를 확인한다. `confirmed_no_overlap_loss`는 두 진단에서 짝 없는 쪽의 손실이 확인된 경우다. `pass`와 `inconclusive`는 각각 기준 통과와 불확실을 뜻한다. D_new 단독 결과는 기존 시스템 대비 비교다.

### 4. 필요해지면 C_new 추가

AWS의 같은 프로젝트에서 아래 명령을 실행한다. C_new 체크포인트를 D_new와 같은 방식으로 TITAN에 옮긴다.

```bash
python -u scripts/modernbert_document_expansion.py train \
  --arm C_new --epochs 3 --device cuda:0 --precision bfloat16 --auto-microbatch \
  --run-id docexp_c_new 2>&1 | tee -a runs/docexp_c_new.log
```

TITAN에서 C_new epoch 2·3의 fit 점수를 만든 뒤, 아래 정식 대조 `select` 명령에 C_new와 **기존 D_new fit run 두 개**를 모두 넘긴다. 이어서 선택한 C_new의 assessment와 5-review만 새로 채점한다. 같은 D_new 체크포인트를 가리키는 기존 D_new assessment·5-review 및 B0 5-review 점수는 그대로 넘길 수 있다.

## 자산

- `python scripts/package_for_aws.py`로 코드 ZIP을 만든다. `dist/modernbert_aws_inputs.tar.gz`의 원본·전처리·Stage 1 archive와 `dist/modernbert_mine_titan_transfer.tar`를 올린다. mining tar는 `runs/` 아래에 푼다. [SageMaker 환경](ModernBERT_AWS_실행.md)
- 파일럿에는 `runs/modernbert_train_from_titan`의 `epoch_02.pt`, `execution.json`, `summary.json`이 필요하다. 본실험은 고정 revision의 공개 체크포인트를 읽는다.
- 채점·평가에는 `configs/modernbert_document_expansion.json`의 probe·fusion·5-review 후보와 baseline NPZ 및 영수증을 가져온다. test 후보 run에는 `test_candidates.npz`, `test_epoch_02_logits.npz`, `execution.json`, `summary.json`이 필요하다. 로컬 legacy 비교에는 `data/processed/`의 canonical manifest와 입력도 사용한다.
- 가중치 캐시가 준비된 장비에서는 `--offline`을 붙인다. `--score-gpus`는 노출한 GPU UUID 순서에 따른 CUDA 번호다.

## 로컬 검증 및 AWS 학습

```bash
python scripts/modernbert_document_expansion.py legacy --run-id docexp_legacy
python scripts/modernbert_document_expansion.py train --arm D_new --smoke --offline \
  --mining-run runs/modernbert_mine_cpu_smoke_20261119 --run-id docexp_smoke_d
python -u scripts/modernbert_document_expansion.py train --arm D --limit 1024 \
  --device cuda:0 --auto-microbatch --run-id docexp_pilot_d
python -u scripts/modernbert_document_expansion.py train --arm C_new --epochs 3 \
  --device cuda:0 --auto-microbatch --run-id docexp_c_new
python -u scripts/modernbert_document_expansion.py train --arm D_new --epochs 3 \
  --device cuda:0 --auto-microbatch --run-id docexp_d_new
```

파일럿 C와 선택 사항인 T_new에는 각각 `--arm C`, `--arm T_new`와 새 run ID를 지정한다. smoke는 16개 학습 질의와 64토큰 상한을 쓰며, 채점에도 `--smoke`를 붙이면 24개 질의와 후보 12개로 실행할 수 있다. 전체 데이터의 성능은 전체 실행으로 측정한다.

자동 microbatch 기록은 `microbatch_calibration.json`에 저장된다. 후보별 측정 시간을 늘리려면 `--calibration-updates 50`을 지정한다. microbatch 1에서도 OOM이면 `--gradient-checkpointing`으로 새 run을 만든다. 같은 run에서 중단된 학습·채점을 재개할 때는 원래 명령에 `--resume`을 추가한다.

## TITAN 채점 및 CPU 평가

아래는 epoch 2의 fit 채점 예다. 선택 대상 epoch마다 명령의 `--epoch`와 run ID를 바꾸고, 모든 fit run을 `--fit-run`으로 넘긴다.

```bash
python -u scripts/modernbert_document_expansion.py score --kind probe --half fit \
  --train-run runs/docexp_c_new --epoch 2 --score-gpus 0 1 2 --offline --run-id docexp_c_fit_e2
python -u scripts/modernbert_document_expansion.py score --kind probe --half fit \
  --train-run runs/docexp_d_new --epoch 2 --score-gpus 0 1 2 --offline --controls --run-id docexp_d_fit_e2
python scripts/modernbert_document_expansion.py select --run-id docexp_selection \
  --fit-run runs/docexp_c_fit_e2 --fit-run runs/docexp_d_fit_e2
```

`--controls`는 올바른 참조·첨부 없음·타상품 참조 진단을 추가한다. `select`가 fit 절반에서 고른 팔별 epoch은 `summary.json`의 `selected_fused`에 있다. 아래 `C_EPOCH`와 `D_EPOCH`에는 그 값을 지정한다. T_new를 선택에 포함했다면 assessment에도 같은 방식으로 추가한다.

```bash
python -u scripts/modernbert_document_expansion.py score --kind probe --half assessment \
  --train-run runs/docexp_c_new --epoch "$C_EPOCH" --score-gpus 0 1 2 --offline --run-id docexp_c_assess
python -u scripts/modernbert_document_expansion.py score --kind probe --half assessment \
  --train-run runs/docexp_d_new --epoch "$D_EPOCH" --score-gpus 0 1 2 --offline --run-id docexp_d_assess

python -u scripts/modernbert_document_expansion.py score --kind five --train-run runs/modernbert_train_from_titan \
  --epoch 2 --score-gpus 0 1 2 --offline --run-id docexp_b0_five
python -u scripts/modernbert_document_expansion.py score --kind five --train-run runs/docexp_c_new \
  --epoch "$C_EPOCH" --score-gpus 0 1 2 --offline --run-id docexp_c_five
python -u scripts/modernbert_document_expansion.py score --kind five --train-run runs/docexp_d_new \
  --epoch "$D_EPOCH" --score-gpus 0 1 2 --offline --full-review --run-id docexp_d_five
python scripts/modernbert_document_expansion.py assess --selection runs/docexp_selection \
  --assessment-run C_new=runs/docexp_c_assess --assessment-run D_new=runs/docexp_d_assess \
  --five-run B0=runs/docexp_b0_five --five-run C_new=runs/docexp_c_five --five-run D_new=runs/docexp_d_five \
  --run-id docexp_assessment
```

## Test와 비교 CSV

`pass` 또는 `inconclusive` 판정 후 설계서의 사전 지정 비교를 진행한다. 아래는 D_new의 묶음 평균 경로다. 전체 5개 첨부 비교에는 test 채점과 별도 CSV run 모두 `--full-review`를 지정한다.

```bash
python -u scripts/modernbert_document_expansion.py score --kind test --train-run runs/docexp_d_new \
  --epoch "$D_EPOCH" --score-gpus 0 1 2 --offline --run-id docexp_d_test
python scripts/modernbert_document_expansion.py submit --arm D_new --selection runs/docexp_selection \
  --assessment runs/docexp_assessment --test-run runs/docexp_d_test --run-id docexp_submission
```

`submit`은 `raw.csv`, `raw_fusion.csv`, `column_norm.csv`, `column_norm_fusion.csv` 및 SHA-256을 저장한다. 보고서에는 dev temperature, train 참조 전용 IDF, 고신뢰 test 의사 짝과 dev에서의 logit 변화가 포함된다. Kaggle 제출과 서버 작업은 기존 프로젝트 방식대로 진행한다.
