# Cross-encoder zero-shot 평가

ModernBERT-base LambdaLoss와 SimLM reranker의 공개 가중치로, 저장된 Contriever MaxSim + BM25 후보를 재정렬한다. 리뷰 다섯 개를 원래 순서대로 연결하고, 각 후보 상품의 title/store/features/description과 쌍으로 넣는다. 체크포인트 revision은 config에 고정했다. ModernBERT는 최대 1,536 tokens, SimLM은 최대 512 tokens를 사용한다. 두 모델의 입력 상한이 다르므로 모델 구조와 입력 길이의 효과가 함께 반영된다. SimLM의 공개 MS MARCO 학습 입력 상한은 192 tokens였다.

기본 평가는 기존 Contriever 검증 쿼리 2,000개와 쿼리당 실제 Top-100 후보를 사용한다. 첫 단계 검색이 놓친 정답은 후보에 추가하지 않는다. 결과는 이미 여러 검색 실험에 사용한 개발 데이터의 성능이다. 순위 동점은 원래 후보 순서를 따른다.

## 프로젝트가 있는 GPU 서버에서 실행

번들을 새 작업 폴더에 푼다. 아래 `BASE_DIR`는 기존 프로젝트 경로 예시다. 그곳에 원본과 `data/processed/contriever`가 있어야 한다. `reference/`의 과제 파일과 후보 인덱스는 번들에 포함되어 있다. 원본 및 전처리 데이터, 모델 가중치는 포함하지 않는다.

```bash
BASE_DIR="$HOME/aiku/cont/contriever_maxsim"
WORK_DIR="$HOME/aiku/cont/reranker_zero_shot"
mkdir -p "$WORK_DIR"
unzip -n "$HOME/reranker_zero_shot_20261118.zip" -d "$WORK_DIR"
cd "$WORK_DIR"
mkdir -p data/processed
ln -s "$BASE_DIR/data/raw" data/raw
ln -s "$BASE_DIR/data/processed/contriever" data/processed/contriever
```

기존 CUDA PyTorch 2.6 이상 환경을 활성화한 뒤 실행한다. SimLM의 PyTorch 체크포인트 로딩에 2.6 이상이 필요하다. 공유 GPU에서는 사용량을 확인하고 비어 있는 장치의 UUID를 지정한다.

```bash
python -m pip install -r environment/requirements-encoder.txt
python -m pip install 'scipy>=1.11'
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

`aikusrv04`의 물리 GPU 0이 비어 있고 UUID가 아래와 일치하면 그대로 사용한다. 장시간 실행은 tmux에서 진행한다.

```bash
export CUDA_VISIBLE_DEVICES=GPU-19207dd8-4879-2d42-3da7-bf9f92de9c74
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
python -u scripts/reranker_zero_shot.py --output runs/reranker_zero_shot_gpu_smoke \
  --limit 4 --top-k 20 --batch-size 4
python -u scripts/reranker_zero_shot.py --output runs/reranker_zero_shot_gpu_full \
  --top-k 100 --batch-size 8
```

첫 실행은 공개 가중치를 Hugging Face에서 내려받는다. 다운로드가 완료된 환경에서 `--offline`을 붙이면 캐시만 사용한다. VRAM이 부족하면 batch size를 낮추고 새 출력 디렉터리에서 재실행한다. 같은 설정의 중단된 실행은 기존 명령에 `--resume`을 추가하면 마지막 저장 블록 다음부터 이어서 실행한다.

`metrics.json`에 기존 후보 순서와 모델별 Recall@10, MRR@10, 후보 Recall, paired bootstrap 구간, 절단 수, 점수 계산 시간, CUDA 피크 할당량을 저장한다. 모델별 NPZ에는 원래 후보 순서에 대응하는 관련도 logits와 실행 진행률이 들어 있다.
