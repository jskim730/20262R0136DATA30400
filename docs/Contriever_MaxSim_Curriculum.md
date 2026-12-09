# Contriever MaxSim 파인튜닝 실험 설계

> 개발 당시 기록이다. 본문의 명령과 `src/`·`scripts/` 경로는 정리 전 구조(commit `5d73d4f`) 기준이며, 현재 실행 방법은 [최종 제출 재현 안내](R2_FULL_재현.md)를 따른다.

## 데이터와 분할

- `data/processed/contriever`의 50,000개 상품과 20,000개 라벨 쿼리를 사용한다. 쿼리 하나는 리뷰 5개와 정답 상품 1개로 구성된다. 학습과 평가에서 상품 입력은 기존 `product_text`의 `title`, `store`, `features`, `description` 순서를 사용한다.
- 4단계 전체 category path를 기준으로 `category_hierarchy.stratified_split`을 사용한다. canonical 쿼리 순서에서 seed 42, train 18,000개, validation 2,000개를 고정한다. 정답 상품 ID는 전체에서 유일하며 양쪽에 500개 경로가 모두 있다. 쿼리별 다른 학습 상품 중 정확히 같은 경로의 상품이 최소 17개 있다.
- Validation 정답 상품 2,000개를 모든 학습 negative pool에서 제외한다. 평가 시에는 상품 50,000개 전체가 검색 대상이다. Validation의 리뷰·라벨은 학습과 mining에서 사용하지 않는다. 상품 category 라벨은 train 쿼리의 정답 ID에서만 가져온다. 상품 입력과 리뷰 입력에는 category 라벨을 붙이지 않는다.
- 이 분할의 train에는 기존 fold 0 outer 4,000개 중 3,586개가 포함된다. 이번 비교군은 새 validation 2,000개에 맞춰 평가한다.

검증한 processed manifest SHA-256은 `54b9edcb86841f91041735607b00fb94bf9a1981da738ec775143ff9afcb1e26`이다. Split의 SHA-256은 `f9f603d34b0efa778d700d5721670f449406a72f7fcd47d9150c7e392cfbb756`이다. Split 해시는 `json.dumps(split, sort_keys=True, separators=(',', ':')).encode()` 기준이다.

## 모델과 점수

기존 frozen 평가와 같은 `facebook/contriever-msmarco` revision `abe8c1493371369031bcb1e02acb754cf4e162fa`에서 시작한다. Query와 doc이 BERT backbone, LoRA adapter, `768 → 128` bias-free token projection을 공유한다. 리뷰 다섯 개를 각각 인코딩하고 상품은 상품당 한 번 인코딩한다. 입력에 E5 prefix나 ColBERT query 확장 토큰을 붙이지 않는다. [Contriever 공식 저장소](https://github.com/facebookresearch/contriever), [Contriever MS MARCO 체크포인트](https://huggingface.co/facebook/contriever-msmarco)

리뷰는 최대 192토큰, 상품은 최대 384토큰을 시작값으로 사용한다. 실제 WordPiece 길이 측정에서 리뷰 100,000개의 10.51%, 상품 50,000개의 25.44%가 이 제한을 넘었다. 제한은 특수 토큰을 포함한 입력 길이다. 토큰 점수와 CE pooling에서는 padding과 tokenizer가 추가한 경계 토큰을 제외한다. 구두점과 본문에서 생긴 `[UNK]`는 점수에 포함한다. 전처리 후 내용 토큰이 0개인 입력에는 유효 토큰 하나를 보장하고 건수를 기록한다.

리뷰 $r$과 상품 $d$의 점수는 L2 정규화한 128차원 토큰의 cosine으로 계산한다. 상품 토큰 축의 최대값을 구하고 유효한 리뷰 토큰에 대해 평균한다. 다섯 리뷰의 점수 중 높은 세 개를 상품별로 골라 평균한다. 리뷰별 토큰 평균은 긴 리뷰가 합계 규모만으로 Top-3에 들 가능성을 줄인다. 기존 ColBERT의 합계를 길이로 나누고, 다섯 리뷰를 개별 인코딩해 집계하는 프로젝트용 변형이다. [ColBERT 논문](https://arxiv.org/abs/2004.12832), [기존 E5 MaxSim 실험](MaxSim_Colab.md)

$$m(r,d)=\frac{1}{|r|}\sum_{i\in r}\max_{j\in d}(z_{ri}^{\top}z_{dj}),\qquad S(q,d)=\operatorname{mean}\big(\operatorname{Top3}_{r\in q} m(r,d)\big).$$

토큰 텐서의 shape은 query `[B,5,Lq,128]`, 상품 `[U,Ld,128]`이다. `U`는 microbatch 내 후보의 고유 상품 수다. 후보 인덱스를 매핑하면 점수는 `[B,8,5] → [B,8]`이고, 각 행에서 정답은 열 0이다. 상품 padding을 max 전에 `-inf`로 마스킹하고 리뷰 padding은 평균의 합계와 분모에서 제거한다. 정규화, 평균 축소, loss는 FP32로 계산하고 GPU matmul은 런타임 precision을 따른다. 기존 `maxsim_scores`, `top3_reviews`, `listwise_loss`를 학습 경로에서 재사용할 수 있다. [MaxSim 구현](../src/review_matching/maxsim.py), [Listwise CE 구현](../src/review_matching/lora_model.py)

## Query와 doc의 category path CE

Query head에는 768차원 backbone hidden state를 리뷰마다 masked mean한 뒤 5개 리뷰를 같은 가중치로 평균한 `[B,768]`을 입력한다. Doc head에는 정답 상품의 masked mean `[B,768]`을 입력한다. 두 head는 각각 4단계 conditional category CE를 계산한다. 각 단계에서 gold parent의 자식에 대해 softmax를 적용하고 네 단계 CE를 평균한다. Query와 정답 doc에 같은 gold path를 사용한다. 상품별 분류 점수가 필요하면 각 경로의 조건부 로그 확률을 합해 전체 경로 점수를 구한다. [계층 분류 구현](../src/review_matching/category_hierarchy.py)

$$\mathcal L=\operatorname{CE}(S/\tau,0)+0.1\,\mathcal L_{q,\mathrm{path}}+0.1\,\mathcal L_{d^+,\mathrm{path}},\qquad \tau=0.05.$$

첫 update부터 세 loss를 적용한다. Ranking loss는 MaxSim projection과 공유 LoRA로, 두 category loss는 각각의 head와 공유 LoRA로 역전파한다. Category loss를 계산할 때 backbone hidden state의 gradient를 유지한다. Ranking의 Top-3와 관계없이 query CE에는 리뷰 5개가 모두 기여한다. 상품 CE는 쿼리당 정답 상품 한 개에 적용해, negative pool의 라벨 보유율이나 stage별 구성 변화가 CE의 표본 가중치를 바꾸지 않게 한다. 최종 검색 순위는 MaxSim으로 계산한다.

## Negative curriculum

정답 하나와 서로 다른 negative 7개로 listwise ranking CE를 계산한다. 비교군과 stage 사이에서 이 크기를 고정한다. 초기에는 explicit negative만 쓰고 gradient accumulation은 optimizer batch 크기만 조절한다.

| Epoch | Random | BM25 | Global dense 또는 MaxSim | Exact same path |
| --- | ---: | --- | --- | --- |
| 1–2 | 4 | 3개, BM25 31–100위 | 0 | 0 |
| 3–4 | 2 | 2개, BM25 1–30위 | 3개, frozen Contriever pooled 11–100위 | 0 |
| 5–6, 연장 시 7–8 | 1 | 1개, BM25 1–30위 | 2개, epoch 4 MaxSim으로 다시 매긴 global 상위 20개 | 3개, epoch 4 MaxSim 기준 같은 path 상위 10개 |

- Stage 2 dense 순위는 기존 frozen Contriever 방식인 리뷰별 masked mean, raw dot product, 후보별 Top-3 집계로 생성한다. Stage 3 global pool은 frozen dense Top-100과 BM25 Top-100의 합집합을 epoch 4 체크포인트로 MaxSim 재채점한다. Same-path pool은 쿼리와 path가 같은 다른 학습 상품 전체를 먼저 모아 같은 체크포인트로 채점한다. 단계 경계에서 만든 pool을 해당 단계 동안 고정한다.
- 정답과 validation 정답 상품을 제거하고, 같은 path → global → BM25 → random 순서로 중복 없이 뽑는다. 각 pool 내부는 seed·epoch·canonical query row로 재현 가능한 비복원 샘플링을 한다. 중복이나 필터로 quota가 비면 같은 source의 저장된 다음 순위부터 채우고 fallback 건수를 남긴다. Random은 카탈로그의 적격 상품 중 균등 추출한다. 표의 same-path 수는 명시적 quota이며 다른 pool에서도 같은 path가 나올 수 있다.
- 고정 train probe와 동일 체크포인트에서 세 단계의 후보를 모두 채점한다. `gold score − negative score`의 중앙값·분위수, negative가 gold보다 높은 비율, 실제 same-path 비율과 중복 제거 건수를 기록한다. 이 지표로 단계별 난이도 증가를 확인한다. 다른 상품 ID의 고득점 후보는 잠재적인 false negative로 점검한다.
- 기존 BM25 Top-100 캐시는 입력 SHA-256, query/catalog ID 순서, 결과 배열 해시가 일치했다. Validation 정답과 자신의 gold를 빼고도 각 train 쿼리에서 최소 85개가 남았으며, 원래 31–100위 구간에서는 최소 58개가 남았다. Dense 및 MaxSim pool은 이번 split과 checkpoint로 새로 만든다.

## 실행과 평가

- 시작 설정은 LoRA `r=8`, `alpha=16`, `dropout=0.05`, BERT attention `query`·`value`다. LoRA LR `2e-5`, projection과 두 category head LR `3e-4`, effective batch 32, GPU microbatch 1을 사용한다. Gradient checkpointing을 사용한다. `auto`는 TITAN Xp에서 FP32, T4에서 FP16 autocast와 GradScaler, BF16 지원 GPU에서 BF16을 선택한다. Scheduler는 처음부터 8 epoch 기준으로 잡고 기본 실행은 6에서 멈춘다. `--resume --until-epoch 8`로 이어서 실행할 수 있다. 학습 상태와 mining pool은 run 디렉터리에 기록한다.
- Smoke는 실제 데이터 일부로 각 curriculum 단계에서 2개 update를 실행한다. 세 loss를 각각 역전파해 category head, 공유 LoRA, token projection으로 gradient가 흐르는지 확인한다. CUDA에서는 최대 길이 리뷰 5개와 상품 8개로 forward/backward를 실행해 학습 피크 VRAM도 기록한다.
- Validation 2,000개를 대상으로 전체 catalog 50,000개에서 exact MaxSim 순위를 계산한다. `best.pt`는 cross-encoder에 넘길 후보 수 `K`의 **Candidate Recall@K**가 가장 높은 체크포인트다. 기존 cross-encoder 설계에 맞춰 `K=200`을 기본값으로 두고, 동률이면 retriever Recall@10이 높은 쪽을 고른다. 둘 다 같으면 먼저 저장한 체크포인트를 유지한다. `last.pt`는 최신 학습 상태를 담는다. [Cross-encoder 설계](Cross_encoder_reranker_설계.md)
- 기본 평가 epoch는 2·4·5·6이며 연장하면 7·8도 평가한다. 각 평가의 체크포인트, validation 쿼리별 gold rank, Top-300 상품 행과 점수를 저장한다. `catalog_ids.json`에서 상품 행을 ID로 매핑한다. 평가 시 dropout을 끄고 각 체크포인트로 상품과 리뷰를 다시 인코딩한다. 상품 점수 동률은 catalog 행 순으로 처리한다. CUDA 평가의 padded FP16 상품 토큰 캐시는 최대 약 4.58 GiB이며, `--catalog-device cpu`로 캐시를 호스트 RAM에 두고 블록 단위로 GPU에 전송할 수 있다.
- Cross-encoder를 붙이면 실제 Top-K 후보만 재정렬하고, 후보에 gold가 빠진 쿼리도 실패로 포함해 전체 validation에서 최종 Recall@10을 계산한다. 따라서 Candidate Recall@K가 해당 후보 집합에서 달성할 수 있는 최종 Recall@10의 상한이다.
- 먼저 frozen Contriever pooled를 동일 validation에서 재평가한다. Frozen 평가와 dense mining도 리뷰 192토큰, 상품 384토큰을 사용한다. 후속 대조 실험에서는 doc CE 기여도를 `λ_doc=0`, MaxSim 기여도를 동일 projection의 평균 벡터 cosine, curriculum 순서의 기여도를 동일한 세 stage 후보를 각 epoch에 섞어서 비교할 수 있다.

## 학교 서버에서 실행

`contriever_maxsim_server_12gb.zip`을 서버에 올리고 새 폴더에 압축을 푼다. ZIP에는 실행 코드, 학습에 필요한 원본과 전처리 catalog/train_gold, BM25 Top-100 캐시가 들어 있다. 첫 실행에 [공개 Contriever 가중치](https://huggingface.co/facebook/contriever-msmarco/tree/main)를 `cache/huggingface`로 받는다. 기존에 다운로드한 Hugging Face 캐시를 쓰려면 설정의 `cache_dir`을 해당 경로로 지정한다.

```bash
unzip contriever_maxsim_server_12gb.zip -d contriever_maxsim
cd contriever_maxsim

# CUDA PyTorch 2.6 이상이 있는 환경을 활성화한 뒤 실행한다.
python -m pip install -r environment/requirements-lora.txt
python scripts/contriever_maxsim_server.py --check-data
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

`aikusrv04`의 GPU 0이 비어 있으면 아래 UUID를 사용한다. 이미 사용 중이면 사용 가능한 GPU의 UUID로 바꾼다. CUDA 환경을 새로 만들 경우 기존 TITAN Xp에서 CUDA forward/backward를 확인한 PyTorch 2.7.1 cu118을 별도 환경에 설치할 수 있다. [PyTorch 설치 명령](https://pytorch.org/get-started/previous-versions/)

```bash
# 필요한 경우 별도 환경에 설치
# python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
export CUDA_VISIBLE_DEVICES=GPU-19207dd8-4879-2d42-3da7-bf9f92de9c74
python -u scripts/contriever_maxsim_server.py --smoke --run-id contriever_smoke
```

Smoke의 `smoke_max_length`에서 학습 peak VRAM을 확인한다. 전체 평가의 캐시까지 VRAM 여유를 확보하려면 본 실행에 `--catalog-device cpu`를 추가한다. 이 옵션은 같은 FP16 캐시를 RAM에 둔다. 전체 평가와 mining에 시간이 걸리므로 아래 명령은 tmux 세션에서 실행한다.

```bash
set -o pipefail
python -u scripts/contriever_maxsim_server.py --run-id contriever_maxsim_v1 \
  2>&1 | tee contriever_maxsim_v1.log
cat runs/contriever_maxsim_v1/summary.json
```

중단 후 재개할 때는 같은 run ID에 `--resume`을 붙인다. 6 epoch 결과를 확인한 뒤 8 epoch까지 연장하려면 아래처럼 실행한다. `best.pt`에는 LoRA, projection, 두 category head가 들어 있다. `last.pt`에는 재개에 필요한 optimizer, scheduler, scaler, RNG 및 진행 위치도 들어 있다.

```bash
python -u scripts/contriever_maxsim_server.py --run-id contriever_maxsim_v1 \
  --resume --until-epoch 8 2>&1 | tee -a contriever_maxsim_v1.log
```

로컬에서 데이터와 split을 검증했고, 작은 BERT를 사용한 CPU smoke로 세 단계의 학습과 mining, 평가, 체크포인트 저장을 확인했다. 실제 Contriever 체크포인트와 12GB GPU의 피크 VRAM은 서버 smoke에서 확인한다.
