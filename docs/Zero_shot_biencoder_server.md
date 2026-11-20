# Zero-shot bi-encoder 서버 평가

## 실행

`zeroshot_biencoder_server.zip`을 서버의 작업 디렉터리에 올린 후 새 디렉터리에 압축을 푼다. ZIP에는 실행 코드, 설정, 그리고 해시 검증에 필요한 원본 및 전처리 catalog/train_gold가 들어 있다. 기존 프로젝트에 코드만 복사해서 실행할 때는 동일한 canonical 데이터와 `data/processed/manifest.json`을 사용한다. 첫 실행에서 Hugging Face 체크포인트를 내려받아 `cache/huggingface`에 캐시한다. 리뷰 및 상품 인코딩은 서버의 로컬 PyTorch에서 수행한다.

```bash
unzip zeroshot_biencoder_server.zip -d zeroshot_biencoder
cd zeroshot_biencoder

# 기존 CUDA PyTorch >= 2.6 환경을 먼저 활성화한다.
python -m pip install -r environment/requirements-encoder.txt
python scripts/zeroshot_biencoder.py --check-data
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

`aikusrv04`의 GPU 0이 비어 있으면 아래 UUID를 사용한다. GPU가 사용 중이면 사용할 수 있는 GPU의 UUID로 바꾼다. TITAN Xp의 기본 추론 설정은 FP32다.

```bash
export CUDA_VISIBLE_DEVICES=GPU-19207dd8-4879-2d42-3da7-bf9f92de9c74
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0)); print((torch.ones((2, 2), device='cuda') @ torch.ones((2, 2), device='cuda')).sum().item())"
python -u scripts/zeroshot_biencoder.py --smoke --run-id biencoder_smoke
```

Smoke는 outer의 처음 8개 쿼리와 해당 정답을 포함한 소규모 카탈로그로 세 체크포인트의 로딩, 인코딩, 검색, 저장을 확인한다. 전체 평가는 아래처럼 실행한다. 긴 실행은 `tmux` 세션 안에서 시작하면 된다.

```bash
set -o pipefail
python -u scripts/zeroshot_biencoder.py --run-id biencoder_outer_v1 \
  2>&1 | tee biencoder_outer_v1.log
cat runs/biencoder_outer_v1/metrics.csv
```

기존 run 디렉터리가 있으면 새 `--run-id`를 쓴다. 개별 모델 실행은 `--models simlm`, `--models contriever`, `--models cotmae`로 지정한다. `--batch-size`는 인코딩 배치 크기이고 `--search-batch-size`는 검색 시 한 번에 처리할 쿼리 수다.

## 비교 설정

- Canonical processed catalog 50,000개 전체를 검색한다. 기존 LoRA의 gold-product 그룹 분할을 재생성해 seed 42, 5 folds 중 fold 0 outer 개발 쿼리 4,000개를 사용한다.
- 모델마다 동일한 상품 필드 title, store, features, description을 입력한다. 리뷰는 원래 순서대로 다섯 개를 개별 인코딩한다. 공통 512-token 한도를 적용하며 SimLM의 title/body는 BERT text pair로 넣는다. 이 길이는 SimLM 카드의 query 32 / passage 144 예제와 다르며, 각 입력의 실제 절단 비율을 기록한다.

| 모델 | 토큰 pooling | 리뷰–상품 점수 |
| --- | --- | --- |
| [SimLM](https://huggingface.co/intfloat/simlm-base-msmarco-finetuned) | 마지막 층 CLS | L2 정규화 후 내적 |
| [Contriever](https://huggingface.co/facebook/contriever-msmarco) | attention mask를 적용한 mean | 원래 벡터 내적 |
| [CoT-MAE](https://huggingface.co/caskcsg/cotmae_base_msmarco_retriever) | 마지막 층 CLS | 원래 벡터 내적 |

Contriever는 공식 BEIR 기본 scoring을 사용한다. CoT-MAE는 공식 fine-tuning 스크립트의 BERT-base-uncased tokenizer를 사용하며, Hub에서 해석한 체크포인트 commit을 실행 결과에 기록한다. [Contriever 평가 코드](https://github.com/facebookresearch/contriever/blob/main/src/beir_utils.py), [CoT-MAE 평가 코드](https://github.com/caskcsg/ir/blob/main/cotmae/msmarco/eval_msmarco.sh), [CoT-MAE 논문](https://arxiv.org/html/2208.07670#S4.SS3)

상품별 리뷰 점수 다섯 개에서 가장 높은 두 개 또는 세 개를 골라 평균한다. 전체 카탈로그에 대한 FP32 내적과 정확한 정답 순위를 계산하며, 동점은 원래 상품 행 순서를 따른다.

## 결과

- `metrics.csv`의 **Top-2 Recall@10**을 모델 선택 기준으로 사용한다. Recall@100, MRR@10, Top-3도 같은 평가에서 확인할 수 있다.
- `summary.json`에는 모델 간 Top-2 Recall@10 차이의 쿼리 단위 paired bootstrap 95% 구간, 처리 시간, 절단 통계, GPU 피크 할당량이 들어 있다. `query_ids.json`과 `*_gold_ranks.npz`는 쿼리별 순위를 같은 순서로 저장한다.
- 세 모델은 MS MARCO에서 학습된 공개 체크포인트다. Zero-shot은 이 프로젝트 데이터로 파인튜닝 없이 평가한다는 뜻이다. 이 outer 분할은 과거 실험에 사용한 개발 데이터이며 모델 선택 점수로 해석한다. 최종 제출에 적용할 때는 과제의 학습 데이터 요건을 별도로 적용한다. [학습 데이터 검토](PLM_학습데이터_적격성_검토.md)

## E5-large v1 비교

`zeroshot_biencoder_e5_v1_patch.zip`을 기존 `~/aiku/zeroshot_biencoder`에 올린다. 기존 환경을 활성화한 뒤 GPU 점유 상태를 확인하고 아래 명령을 실행한다. `--run-id`에 해당하는 폴더가 이미 있으면 새 이름을 쓴다.

```bash
cd ~/aiku/zeroshot_biencoder
unzip -o zeroshot_biencoder_e5_v1_patch.zip
conda activate biencoder-zs
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
# GPU 0이 비어 있을 때 사용한다.
export CUDA_VISIBLE_DEVICES=GPU-19207dd8-4879-2d42-3da7-bf9f92de9c74
set -o pipefail
python -u scripts/zeroshot_biencoder.py --config configs/zeroshot_biencoder_e5_v1.json \
  --smoke --run-id e5_v1_smoke
```

Smoke가 성공하면 tmux에서 본 평가를 실행한다.

```bash
python -u scripts/zeroshot_biencoder.py --config configs/zeroshot_biencoder_e5_v1.json \
  --run-id e5_v1_outer_v1 2>&1 | tee e5_v1_outer_v1.log
cat runs/e5_v1_outer_v1/metrics.csv
tar -czf e5_v1_outer_v1_results.tar.gz runs/e5_v1_outer_v1
```

동일한 outer 쿼리 4,000개와 전체 카탈로그 50,000개, 상품 최대 512토큰, FP32에서 비교한다. E5에는 `query: `와 `passage: ` 접두사, masked mean pooling, L2 정규화를 적용한다. 기존 Contriever의 Top-2 Recall@10은 40.675%, Recall@100은 75.525%다. [E5-large 공식 모델 카드](https://huggingface.co/intfloat/e5-large)
