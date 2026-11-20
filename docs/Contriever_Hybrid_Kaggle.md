# Contriever hybrid Kaggle 제출

생성기 하나로 제출 CSV 두 개를 만든다. 두 파일 모두 동일한 테스트 쿼리 19,858개와 카탈로그 50,000개를 사용하며, 쿼리마다 상품 ID 10개를 제출한다.

| 출력 | 검색과 순위 |
|---|---|
| `contriever_hybrid_rrf_submission.csv` | Stage 1 epoch 5 MaxSim Top-500과 BM25 Top-500의 weighted RRF. `c=20`, BM25 비중 0.20 |
| `contriever_hybrid_lambda_submission.csv` | Stage 1 epoch 5·8과 Stage 2 epoch 4 MaxSim Top-500·300·500, BM25 Top-100의 점수·순위·상품 등장 횟수를 결합한 LambdaMART |

LambdaMART는 기존 검증 2,000개에서 후보 합집합에 정답이 있는 쿼리로 refit했다. 테스트 상품 등장 횟수는 현재 쿼리를 제외하고 `(2000-1)/(19858-1)`을 곱한 뒤 `log1p`를 적용해 refit 당시 bank 크기로 환산한다.

## 1. Windows PowerShell에서 ZIP 전송

`your_id`와 서버 주소를 평소 SSH에 쓰는 값으로 바꾼다.

```powershell
$ServerLogin = "your_id@aikusrv03"
$Bundle = "C:\Users\carpe\Final project\runs\contriever_hybrid_kaggle_20261117.zip"
scp $Bundle "${ServerLogin}:~/"
ssh $ServerLogin
```

## 2. 서버에서 압축 풀기와 데이터 연결

새 작업 디렉터리의 예시는 `~/aiku/cont/contriever_hybrid_kaggle`다. 이전 Contriever 프로젝트 경로는 `~/aiku/cont/contriever_maxsim`을 예시로 썼다. 서버마다 데이터가 있는 위치가 다르면 `BASE_DIR`를 그 경로로 바꾼다.

```bash
BASE_DIR="$HOME/aiku/cont/contriever_maxsim"
WORK_DIR="$HOME/aiku/cont/contriever_hybrid_kaggle"
BUNDLE="$HOME/contriever_hybrid_kaggle_20261117.zip"

sha256sum "$BUNDLE"
ls -l "$BASE_DIR"/data/raw/{catalog,train_gold,test_queries}.json
ls -l "$BASE_DIR"/data/processed/contriever/{catalog,train_gold,test_queries,manifest}.json
```

ZIP의 SHA-256은 `c440fafcd70ec1752bd329d877715e6eed67ecbdbbd6b8472bcac30d9e44a682`다. 학습 디렉터리에 테스트 파일이 없다면 이전 `contriever_submission_20261116.zip`을 풀어 둔 디렉터리도 `BASE_DIR`로 쓸 수 있다. 데이터 파일이 모두 있는 것을 확인한 다음 아래를 실행한다.

```bash
mkdir -p "$WORK_DIR"
unzip "$BUNDLE" -d "$WORK_DIR"
cd "$WORK_DIR"
mkdir -p data/processed logs

for name in catalog train_gold test_queries; do
  ln -s "$BASE_DIR/data/raw/$name.json" "data/raw/$name.json"
done
ln -s "$BASE_DIR/data/processed/contriever" data/processed/contriever
```

ZIP에는 코드, 세 체크포인트, 재학습한 LambdaMART, 테스트 BM25 캐시가 들어 있다. 원본 및 전처리 JSON은 위 링크를 통해 기존 파일을 읽는다. 생성기는 원본과 전처리 데이터의 해시를 확인한다.

## 3. tmux에서 Python 환경과 GPU 확인

아래 명령으로 tmux 세션에 들어간다. 이후 환경 활성화와 GPU 설정은 세션 안에서 한다.

```bash
tmux new -s contriever-kaggle
```

이전 Stage 2에 썼던 CUDA PyTorch 환경을 평소처럼 활성화한다. 이전 프로젝트의 `.venv`를 쓰던 경우에만 다음 줄을 실행한다.

```bash
source "$HOME/aiku/cont/contriever_maxsim/.venv/bin/activate"
```

작업 경로와 GPU 상태를 확인한다.

```bash
cd "$HOME/aiku/cont/contriever_hybrid_kaggle"
command -v python
nvidia-smi -i 2 --query-gpu=index,uuid,name,memory.used,memory.free --format=csv
nvidia-smi -i 2 --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
free -h
```

`aikusrv03`에서 물리 GPU 2의 점유 상태를 확인한 뒤 아래를 실행한다. 물리 GPU 2만 노출되므로 Python과 생성기에는 `cuda:0`을 지정한다.

```bash
GPU_UUID=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python -c 'import transformers, peft, scipy, lightgbm; print("LightGBM", lightgbm.__version__); assert lightgbm.__version__ == "4.6.0"'
```

패키지 import가 실패하거나 LightGBM 버전이 다르면 활성화한 CUDA 환경에서 다음을 실행한 뒤 위 두 Python 명령을 다시 확인한다.

```bash
python -m pip install -r environment/requirements-lora.txt \
  -r environment/requirements-lambdamart.txt \
  -r environment/requirements-review-memory.txt
```

기존 Contriever 모델 캐시를 재사용한다. 캐시가 다른 위치에 있다면 `CACHE_DIR`를 바꾼다. 선택한 위치에 모델 캐시가 없으면 첫 실행에서 공개 Contriever 모델을 내려받는다.

```bash
CACHE_DIR="$HOME/aiku/cont/contriever_maxsim/cache/huggingface"
```

## 4. GPU smoke

`--catalog-device cpu`는 상품 토큰 벡터를 서버 RAM에 두고 MaxSim은 GPU에서 계산한다. `--encode-batch 8`은 인코딩 배치 크기다. 전체 카탈로그의 FP16 벡터만 최대 약 4.6 GiB의 RAM을 쓴다.

```bash
set -o pipefail
python -u scripts/contriever_hybrid_kaggle.py generate \
  --device cuda:0 --catalog-device cpu --encode-batch 8 \
  --cache-dir "$CACHE_DIR" --smoke \
  --run-id contriever_hybrid_kaggle_smoke 2>&1 | tee logs/contriever_hybrid_kaggle_smoke.log
```

테스트 쿼리 4개와 상품 128개로 세 체크포인트 및 두 출력 경로를 점검한다. 로그에 두 `kaggle_csv_verified` 이벤트가 나오면 전체 실행으로 넘어간다. Smoke 파일명은 `_preview.csv`로 끝난다.

## 5. 전체 추론과 모니터링

같은 tmux 세션에서 실행한다. `--smoke`를 빼고 전체 실행에 별도의 run ID를 준다.

```bash
python -u scripts/contriever_hybrid_kaggle.py generate \
  --device cuda:0 --catalog-device cpu --encode-batch 8 \
  --cache-dir "$CACHE_DIR" \
  --run-id contriever_hybrid_kaggle_test 2>&1 | tee logs/contriever_hybrid_kaggle_test.log
```

- `kaggle_bm25_cache`에서 테스트 19,858개의 사전 계산된 BM25를 불러온다.
- `maxsim_search`의 `done`과 `total`로 체크포인트별 진행 상황을 확인한다. Epoch 5가 끝나면 RRF CSV가 먼저 생성된다.
- Epoch 8과 Stage 2 epoch 4 검색 후 LambdaMART CSV가 생성된다. `summary.json`의 `status`가 `complete`면 둘 다 완료된 상태다.

추론을 유지하면서 tmux에서 나오려면 `Ctrl+B`를 누른 다음 `D`를 누른다. 분리 후 SSH 터미널을 닫아도 된다. 로그만 확인하려면 다시 SSH로 접속해서 아래를 실행한다. 여기서 `Ctrl+C`는 로그 보기만 종료한다.

```bash
cd "$HOME/aiku/cont/contriever_hybrid_kaggle"
tail -f logs/contriever_hybrid_kaggle_test.log
```

작업 화면으로 돌아가려면 `tmux attach -t contriever-kaggle`을 실행한다.

### 실행이 끊겼을 때

기존 추론 프로세스가 종료된 뒤 같은 Python 환경, GPU 종류, 배치, 카탈로그 위치, run ID로 재개한다. 새 셸이라면 3단계의 환경 활성화와 GPU 설정부터 다시 적용한다. 완료된 체크포인트 검색은 디스크의 순위를 쓰고, 중간에 멈춘 체크포인트는 저장 지점부터 이어서 검색한다. 카탈로그 인코딩은 중단한 체크포인트에서 다시 수행할 수 있다.

```bash
cd "$HOME/aiku/cont/contriever_hybrid_kaggle"
CACHE_DIR="$HOME/aiku/cont/contriever_maxsim/cache/huggingface"
set -o pipefail
python -u scripts/contriever_hybrid_kaggle.py generate \
  --device cuda:0 --catalog-device cpu --encode-batch 8 \
  --cache-dir "$CACHE_DIR" --resume \
  --run-id contriever_hybrid_kaggle_test 2>&1 | tee -a logs/contriever_hybrid_kaggle_test.log
```

OOM을 해결하기 위해 `--encode-batch 4`로 바꾼다면 새 run ID를 사용한다. RRF만 별도로 생성할 때는 새 run ID에 `--variant rrf`를 추가한다.

## 6. 최종 CSV 확인과 가져오기

서버에서 파일을 확인한다. 기본 출력 경로 기준으로 각 파일은 헤더 포함 19,859줄이다. 생성기가 쿼리 순서와 열 11개, 행마다 중복 없는 카탈로그 상품 ID 10개를 검사한다.

```bash
cd "$HOME/aiku/cont/contriever_hybrid_kaggle"
OUT="runs/contriever_hybrid_kaggle_test"
wc -l "$OUT"/contriever_hybrid_{rrf,lambda}_submission.csv
python -c 'import json; from pathlib import Path; s=json.loads(Path("runs/contriever_hybrid_kaggle_test/summary.json").read_text()); print(s["status"], s["outputs"])'
```

로컬 Windows PowerShell에서 내려받는다. 서버 쪽 작업 디렉터리나 run ID를 바꿨다면 `$RemoteOut`도 맞춘다.

```powershell
$ServerLogin = "your_id@aikusrv03"
$RemoteOut = "aiku/cont/contriever_hybrid_kaggle/runs/contriever_hybrid_kaggle_test"
$LocalOut = "C:\Users\carpe\Final project\runs\contriever_hybrid_kaggle_test_exports"
New-Item -ItemType Directory -Force -Path $LocalOut | Out-Null
scp "${ServerLogin}:$RemoteOut/contriever_hybrid_rrf_submission.csv" $LocalOut
scp "${ServerLogin}:$RemoteOut/contriever_hybrid_lambda_submission.csv" $LocalOut
```

Kaggle에서 두 파일을 각각 제출하고 같은 리더보드 뷰의 Recall@10을 비교한다.
