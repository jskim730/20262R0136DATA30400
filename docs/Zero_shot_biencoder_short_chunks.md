# 짧은 상품 청크 zero-shot 평가

기존 `~/aiku/zeroshot_biencoder`에서 `zeroshot_biencoder_short_chunks_patch.zip`을 푼다. ZIP에는 수정한 코드와 이 문서가 들어 있다. 기존 환경, 입력 데이터, 모델 캐시와 `runs/biencoder_outer_v1`을 사용한다.

```bash
cd ~/aiku/zeroshot_biencoder
unzip -o zeroshot_biencoder_short_chunks_patch.zip
conda activate biencoder-zs
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

GPU 0이 비어 있으면 아래 UUID를 사용한다. 다른 GPU에서 실행할 때는 해당 UUID로 바꾼다. 이전 tmux 세션을 사용하거나 새 세션을 시작한다.

```bash
export CUDA_VISIBLE_DEVICES=GPU-19207dd8-4879-2d42-3da7-bf9f92de9c74
set -o pipefail
python -u scripts/zeroshot_biencoder.py --smoke --product-chunk-length 128 \
  --run-id biencoder_chunk128_smoke
```

세 모델의 `model_complete`가 확인되면 같은 tmux 세션에서 본 평가를 실행한다.

```bash
python -u scripts/zeroshot_biencoder.py --product-chunk-length 128 \
  --baseline-run runs/biencoder_outer_v1 --run-id biencoder_chunk128_outer_v1 \
  2>&1 | tee biencoder_chunk128_outer_v1.log

python -u scripts/zeroshot_biencoder.py --models simlm --product-chunk-length 144 \
  --baseline-run runs/biencoder_outer_v1 --run-id biencoder_simlm_chunk144_outer_v1 \
  2>&1 | tee biencoder_simlm_chunk144_outer_v1.log
```

## 비교 설정

- **공통 길이**는 SimLM, Contriever, CoT-MAE 모두 상품 청크당 최대 128토큰이다. **SimLM 144**는 공식 passage 길이로 추가 평가한다. CoT-MAE는 128토큰 단위로 사전학습했다. [SimLM 공식 인코딩 스크립트](https://github.com/microsoft/unilm/blob/master/simlm/scripts/encode_marco.sh) · [CoT-MAE 논문](https://arxiv.org/html/2208.07670#S5.SS1)
- 상품은 기존 평가에서 인코딩한 최대 512토큰을 먼저 얻고, 그중 내용 토큰만 순서대로 겹침 없이 나눈다. 128·144 한도는 special token을 포함한다. 이 설계로 512 한도 밖의 내용이 결과에 들어오지 않는다.
- SimLM은 제목/본문 BERT 세그먼트를 유지한다. 제목이 들어 있지 않은 본문 청크에는 모델 카드의 제목 기본값 `-`를 쓴다. 원래 짧은 상품의 모델 입력은 그대로 사용한다. [SimLM 모델 카드](https://huggingface.co/intfloat/simlm-base-msmarco-finetuned)
- 리뷰 5개는 기존 512토큰 설정으로 각각 임베딩한다. 리뷰마다 한 상품의 모든 청크에서 최고 점수를 가져오고, 그 다섯 점수를 상품별 Top-2 또는 Top-3로 집계한다. 긴 상품은 청크가 많아서 높은 점수를 얻을 기회가 늘어난다.
- 기존 outer 개발 쿼리 4,000개와 카탈로그 50,000개 전체를 검색한다. `metrics.csv`에 성능, `summary.json`에 청크 수, 처리 시간, 기존 512 평가 대비 쿼리별 paired Recall@10 차이와 95% 구간을 기록한다. `--baseline-run`은 기존 실행의 데이터, 쿼리 순서, 모델 설정, 정밀도와 해석된 체크포인트 revision을 대조한다.
