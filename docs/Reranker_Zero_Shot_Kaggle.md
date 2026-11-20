# ModernBERT와 SimLM zero-shot Kaggle 제출

테스트 쿼리 19,858개에 대해 두 제출 파일을 만든다. Stage 1 epoch 5 Contriever MaxSim과 BM25를 weighted RRF로 합쳐 Top-100 후보를 한 번 저장한다. 두 reranker는 같은 후보 중 상위 30개를 각각 채점한다. 쿼리마다 원래 순서의 리뷰 다섯 개를 연결하고 상품 title, store, features, description과 쌍으로 넣는다. ModernBERT는 최대 1,536 tokens, SimLM은 최대 512 tokens를 받는다.

Zero-shot은 두 reranker에 프로젝트 데이터로 추가 학습을 하지 않았다는 뜻이다. 첫 단계 Contriever는 기존 프로젝트 학습 체크포인트다. 기본 Top-30이면 모델당 595,740쌍을 채점하며, `--top-k 100`이면 모델당 1,985,800쌍을 채점한다. 두 모델과 이전 RRF CSV의 Kaggle 점수를 비교할 수 있다.

## 1. 전송 및 데이터 연결

로컬 PowerShell에서 사용 중인 계정으로 ZIP을 전송한다.

```powershell
$Server = "aikusrv03@aikusrv03"
$Bundle = "C:\Users\carpe\Final project\runs\reranker_zero_shot_kaggle_20261118.zip"
scp $Bundle "${Server}:~/"
ssh $Server
```

서버에서 기존 프로젝트 데이터 경로를 확인한다. `BASE_DIR`에는 raw JSON 3개와 Contriever 전처리 디렉터리가 필요하다. Stage 1 학습 시 테스트 JSON을 복사하지 않았다면 이전 Contriever 제출 번들을 풀어 둔 경로를 사용한다. 새 ZIP에는 Stage 1 체크포인트, 테스트 BM25 캐시, 코드, 과제 reference 파일, taxonomy가 들어 있다. 리뷰 JSON은 서버에 이미 있는 파일로 연결한다.

```bash
BASE_DIR="$HOME/aiku/cont/contriever_maxsim"
WORK_DIR="$HOME/aiku/cont/reranker_zero_shot_kaggle"
ls -l "$BASE_DIR"/data/raw/{catalog,train_gold,test_queries}.json
ls -l "$BASE_DIR"/data/processed/contriever/{catalog,train_gold,test_queries,manifest}.json

mkdir -p "$WORK_DIR"
unzip -n "$HOME/reranker_zero_shot_kaggle_20261118.zip" -d "$WORK_DIR"
cd "$WORK_DIR"
mkdir -p data/processed logs
for name in catalog train_gold test_queries; do
  ln -s "$BASE_DIR/data/raw/$name.json" "data/raw/$name.json"
done
ln -s "$BASE_DIR/data/processed/contriever" data/processed/contriever
tmux new -s reranker-kaggle
```

## 2. GPU 및 짧은 실행

tmux 안에서 기존 CUDA PyTorch 2.6 이상 환경 `contriever-maxsim`을 활성화한다.

```bash
cd "$HOME/aiku/cont/reranker_zero_shot_kaggle"
conda activate contriever-maxsim
nvidia-smi -i 2
```

물리 GPU 2번이 비어 있으면 UUID를 조회해 이 셸에만 노출한다. 필요한 의존성이 빠졌으면 기존 CUDA 환경에 `python -m pip install -r environment/requirements-lora.txt -r environment/requirements-review-memory.txt`를 실행한다.

```bash
GPU_UUID=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
python -c 'import torch, transformers, scipy, peft; print(torch.__version__, transformers.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
CACHE_DIR="$HOME/aiku/cont/contriever_maxsim/cache/huggingface"
set -o pipefail

python -u scripts/contriever_hybrid_kaggle.py generate \
  --variant rrf --export-candidates --device cuda:0 --catalog-device cpu \
  --encode-batch 8 --cache-dir "$CACHE_DIR" --smoke --run-id reranker_candidates_smoke \
  2>&1 | tee logs/candidates_smoke.log

python -u scripts/reranker_zero_shot.py --mode submit \
  --candidate-run runs/reranker_candidates_smoke --output runs/reranker_kaggle_smoke \
  --device cuda --limit 4 --top-k 20 --batch-size 4 \
  2>&1 | tee logs/reranker_smoke.log
```

두 모델 모두 `CSV verified`를 출력하면 전체 실행으로 넘어간다. 처음 실행할 때 공개 체크포인트를 Hugging Face에서 내려받는다. Reranker 캐시가 완성된 뒤에는 `--offline`으로 실행할 수 있다.

## 3. 기존 contriever-kaggle 순위 재사용

기존 세션에서 `maxsim_search`의 `epoch5_ranks`가 `19858/19858`까지 기록됐으면, 해당 순위를 그대로 쓰면 된다. `PREVIOUS_RUN`은 기존 작업의 실제 run 폴더로 맞춘다. 아래 명령은 기존 폴더를 읽고 새 후보 폴더를 만든다. GPU는 필요하지 않다. 같은 GPU에서 점수를 매길 때는 기존 작업이 GPU를 반납한 뒤 진행한다.

```bash
PREVIOUS_RUN="$HOME/aiku/cont/contriever_hybrid_kaggle/runs/contriever_hybrid_kaggle_test"
python -u scripts/contriever_hybrid_kaggle.py export-candidates \
  --from-run "$PREVIOUS_RUN" --run-id reranker_candidates_test
```

## 4. 전체 제출 생성

재사용할 순위 파일이 없는 경우에만 후보를 새로 계산한다.

```bash
python -u scripts/contriever_hybrid_kaggle.py generate \
  --variant rrf --export-candidates --device cuda:0 --catalog-device cpu \
  --encode-batch 8 --cache-dir "$CACHE_DIR" --run-id reranker_candidates_test \
  2>&1 | tee logs/candidates_test.log
```

후보 준비가 끝나면 두 reranker를 실행한다.

```bash
python -u scripts/reranker_zero_shot.py --mode submit \
  --candidate-run runs/reranker_candidates_test --output runs/reranker_kaggle_test \
  --device cuda --top-k 30 --batch-size 8 --query-block 32 \
  2>&1 | tee logs/reranker_test.log
```

실행이 중단되면 해당 작업에 같은 인수로 `--resume`을 추가한다. 배치 변경이 필요하면 별도 run 경로를 쓴다. tmux에서 `Ctrl+B`, `D`로 나간 뒤 다시 보려면 `tmux attach -t reranker-kaggle`을 사용한다.

이전 번들에서 TITAN Xp의 ModernBERT가 `GPUTooOldForTriton`으로 멈추면 같은 실행을 아래와 같이 재개한다. 이미 만든 후보 폴더를 사용한다.

```bash
TORCHDYNAMO_DISABLE=1 python -u scripts/reranker_zero_shot.py --mode submit \
  --candidate-run runs/reranker_candidates_test --output runs/reranker_kaggle_test \
  --device cuda --top-k 30 --batch-size 8 --query-block 32 --resume \
  2>&1 | tee -a logs/reranker_test.log
```

새 실행에는 Pascal 호환 패치를 적용할 수 있다. 패치는 CUDA capability 7.0 미만에서 ModernBERT의 `reference_compile`을 끈다. 채점 코드 파일의 해시가 재개 검증에 들어가므로 이전 번들로 만든 점수 파일은 위 명령으로 이어간다.

```bash
wc -l runs/reranker_kaggle_test/*_submission.csv
cat runs/reranker_kaggle_test/summary.json
```

제출할 파일은 `modernbert_zero_shot_submission.csv`와 `simlm_zero_shot_submission.csv`다. 각 파일은 헤더 포함 19,859줄이다. 스크립트가 원래 쿼리 순서, 11개 열, 행마다 유효하고 중복 없는 상품 ID 10개를 검사한다. `runs/reranker_candidates_test/contriever_hybrid_rrf_submission.csv`는 재정렬 전 비교 기준이다. Kaggle에 두 reranker CSV를 각각 제출하면 된다.
