# E5-large LoRA 검색 학습과 계층 카테고리 보조 헤드

> 과거 E5 v2 LoRA 학습 기록이다. 실행 당시 코드와 노트북은 full_05 run의 해시 검증용 스냅숏에 있다.

2026-11-05. 진입점은 `notebooks/06_e5_large_lora.ipynb`, 공통 구현은
`src/review_matching/lora_{model,data,training}.py`, 설정은 `configs/lora_e5_large.json`이다.
기존 frozen encoder, 검색 실험, MLP/LambdaMART 실험 파일을 보존한다.

## 선택한 헤드와 이유

현재 taxonomy의 깊이별 prefix class 수는 **13, 38, 136, 500**, 부모당 최대 자식 수는
**13, 10, 20, 16**이다. 최대 16칸을 공유하는 방식도 가능하지만, 각 칸의 의미가 부모마다
달라져 부모 embedding과 조건부 변환이 추가로 필요하다. 여기서는 각 prefix에 고유한 출력
가중치를 두고, 정답 부모의 자식만 허용하는 마스크로 조건부 분포를 정의한다.

```text
리뷰 토큰 [B*5,L]
  → 공유 E5-large + LoRA
  → attention-mask token mean + 기존 L2 normalization [B,5,1024]
      ├─ 상품별 Top-2 cosine 평균 → 검색 loss
      └─ 5개 리뷰 평균 [B,1024]
          → Linear(1024,512) → GELU → Dropout(0.1)
          → 깊이별 Linear(512,C_l), C_l = 13,38,136,500
          → gold-parent child mask → 조건부 category CE
```

헤드는 **877,231개** 파라미터다. 출력에 500개 logit을 계산하는 비용은 E5 학습에 비해 작고,
부모마다 자식 의미를 다른 가중치로 표현할 수 있다. 학습 query가 fold당 14,400개이고
하위 category별 표본이 적으므로 우선 hidden layer 하나와 공유 trunk를 사용한다.
추가 projection을 검색 경로에 넣지 않으며 검색 벡터는 1024차원을 유지한다.
카테고리 입력의 리뷰 평균에는 별도 L2 normalization을 추가하지 않는다.

이 구조는 정답 category를 검색 입력에 넣지 않는다. 학습 중 마스크를 만들 때만 정답 부모를
쓰는 teacher forcing이며, 최종 상품 검색에서는 카테고리 head를 호출하지 않는다.
동일한 이름이라도 전체 prefix가 다르면 다른 class다. 자식이 하나인 분기의 CE는 0이다.

## 목적함수

리뷰별 정규화 벡터를 $q_{ir}$, 정규화 상품 벡터를 $p_j$라고 할 때

$$s(i,j)=\frac{1}{2}\sum_{r\in\operatorname{Top2}_r(q_{ir}^{T}p_j)}q_{ir}^{T}p_j.$$

각 query의 목록 $C_i$는 정답 1개와 서로 다른 negative 7개다.

$$L_{rank}=-\frac{1}{B}\sum_i\log\frac{\exp(s(i,g_i)/\tau)}{\sum_{j\in C_i}\exp(s(i,j)/\tau)},\quad\tau=0.02.$$

이는 **sampled-list softmax cross-entropy**, 또는 one-positive contrastive/InfoNCE 형태다.
50,000개 전체 상품에 대한 softmax나 직접적인 Recall@200/NDCG 최적화는 아니다.
in-batch negatives는 사용하지 않으며 gradient accumulation으로 negative 수가 늘어나지 않는다.
temperature 0.02는 이번 실험의 초기값이다. E5 원학습의 0.01을 그대로 재현한다고 주장하지 않는다.

카테고리 class logit $z_{i\ell c}$는 고정 크기로 출력하지만 유효 자식 집합에서만 정규화한다.

$$P(y_{i\ell}|h_i,y_{i,<\ell})=
\frac{\exp z_{i\ell,y_{i\ell}}}{\sum_{c\in children(y_{i,\ell-1})}\exp z_{i\ell c}},$$
$$L_{cat}=\frac{1}{4}\sum_{\ell=1}^4 CE_\ell,\qquad L=L_{rank}+0.1L_{cat}.$$

깊이별 CE를 평균하므로 0.1은 합산 CE에 곱하는 0.1과 scale이 다르다.
`level_weights`로 깊이 가중치를 변경할 수 있다. class-frequency reweighting, label smoothing,
gradient clipping은 기본 적용하지 않는다. `max_grad_norm=null`이다.
Top-2 검색 gradient는 해당 후보에 선택된 리뷰로 흐르며, category 평균은 다섯 리뷰 모두에
보조 gradient를 전달한다. query와 passage 양쪽에 동일 LoRA를 사용하고 둘 다 역전파한다.

## LoRA와 초기 학습 설정

| 항목 | 초기 설정 |
|---|---|
| 기반 모델 | `intfloat/e5-large-v2`, revision `f169b11e22de13617baa190a028a32f3493550b6` |
| LoRA 위치 | 24개 layer attention `query`, `value` |
| LoRA | rank 8, alpha 16, dropout 0.05, bias 학습 없음 |
| 학습 parameter | LoRA 786,432 + head 877,231 = 1,663,663 |
| 학습률 | LoRA 2e-5, head 3e-4 |
| optimizer | AdamW, weight decay 0.01 |
| schedule | linear warmup 10%, 이후 linear decay |
| epochs | 3; 초기 frozen과 각 epoch를 inner Recall@200으로 비교 |
| batch | microbatch 2 queries, effective 32 queries |
| 실행 | BF16, SDPA, non-reentrant gradient checkpointing, 동적 padding |
| 문서 입력 | prefix 포함 최대 512 tokens; 기존 product field 순서 유지 |

기본 query/value LoRA는 표현 변경과 학습량 사이의 시작점이다. 효과가 부족하다고 확인되기 전에는
FFN까지 범위를 늘리지 않는다. head 규모, LoRA 위치/rank, aggregation, loss weight와 학습률은 설정에서 변경한다.
전체 모델을 FP32로 학습하는 대신 frozen backbone BF16 + PEFT의 trainable adapter FP32를 사용하고,
pooling/정규화/검색 점수/loss는 FP32로 계산한다. 카테고리 head도 FP32다.
BF16/SDPA의 실제 AWS 재현성은 GPU, PyTorch 버전에 따라 달라질 수 있으므로 runtime 버전을 기록한다.

## Negative와 데이터 분할

- 기존 E5-large Top-2 상위 100에서 3개, BM25 상위 100에서 3개, 전체 catalog uniform 1개.
- 정답은 제외하며 같은 목록 안의 중복을 제거한다. 후보가 부족하면 uniform으로 채운다.
- epoch/query/seed로 sampling을 결정한다. mining pool은 frozen baseline을 쓰며 epoch 중 갱신하지 않는다.
- 동일 category라는 이유로 다른 상품을 positive로 만들지 않는다. category 기반 negative 추가는 이번 기본값에 없다.
- 기존 `make_splits`의 상품 ID 그룹, seed 42, 5개 outer fold 중 **fold 0 하나**를 사용한다.
  train 14,400 / inner valid 1,600 / outer 4,000이며 5-fold 학습을 모두 돌리는 설정이 아니다.
- full taxonomy의 구조는 사용하되 category 정답은 학습 fold에만 사용한다.
  held-out query의 리뷰/정답/category를 학습 batch나 mining row에 넣지 않는다.
- 상품 catalog는 모든 단계에 공통으로 알려진 검색 공간이다. held-out 정답 상품도 다른 학습
  query의 negative로 나올 수 있다. 이는 query/정답 대응을 학습시키는 것과 구분한다.
- 이전 BM25와 집계 설계는 전체 dev 결과를 관찰했다. outer fold는 이번 학습/epoch 선택에서
  제외되지만 완전히 한 번도 보지 않은 설계 검증셋이라는 주장은 하지 않는다.

## 로컬 준비와 AWS 실행 순서

1. 로컬에서 후보 준비를 한 번 실행한다.
   `python scripts/lora.py prepare --config configs/lora_e5_large.json`
   기존 dense/BM25 및 encoder summary의 hash와 입력 ID를 확인한다.
2. 생성된 `runs/lora_e5_large_prepared/` 전체를 AWS의 동일 위치로 옮긴다.
   압축 파일은 `runs/`에서 풀어 그 아래 `lora_e5_large_prepared/`가 생기게 한다.
   이 폴더가 있으면 AWS에 기존 dense/BM25 run이나 1GB frozen embeddings가 필요 없다.
3. 사용자가 코드/새 노트북을 GitHub에 push하고 AWS에서 pull한다. 원본/전처리 데이터는 별도 준비한다.
4. AWS `runs/category_head_e5_large_fold0_20261106/`에 로컬 사전학습 결과의
   `category_head.pt`와 `summary.json`을 복사한다. 노트북의 기본 `category` 설정이 이 경로를 사용한다.
   `06_e5_large_lora.ipynb`에서 smoke를 실행하고 `category_head_initialized` 로그,
   유한한 loss와 양수 LoRA gradient를 확인한다.
5. `MODE="full"`과 새 RUN_ID로 설정 셀부터 실행한다. 32-query smoke는 전체 학습 결과가 아니다.
6. inner 결과로 설정/variant를 선택한 후 outer 평가 셀을 실행한다.
7. 선택한 full run으로 catalog/train/test 리뷰를 새 폴더에 재인코딩한다.
8. 학습 폴더와 필요 시 임베딩 폴더를 내려받아 로컬에서 검증하고 AWS를 중지한다.

완료한 run에서 평가나 export만 실행할 때는 노트북의 `RUN_ID`를 해당 이름으로 유지하고
`RUN_TRAINING=False`를 설정한 뒤 필요한 평가/export 옵션을 켠다.

같은 full 분할로 배치 설정을 바꿔 다시 시작할 때는 `FROZEN_BASELINE_RUN_ID`에
이전 full run 이름을 넣는다. 초기 검증 파일을 남긴 run이면 학습이 중단됐어도 재사용할 수 있다.
데이터, 검증 query, 인코더와 점수 계산 설정을 확인한 뒤 저장한 정답 순위에서 점수를 다시 계산한다.
`frozen_valid_reused`가 나오면 초기 검색을 건너뛴 것이다. 학습 후 각 epoch의 검증은 그대로 실행한다.

사전학습 head는 새 run을 시작할 때 한 번 불러온다. 체크포인트 해시, 학습 분할,
E5 버전과 head 구조가 일치하면 가중치를 복원한 뒤 새 optimizer로 공동학습한다.
`RESUME=True`일 때는 `last.pt`의 head와 optimizer 상태를 사용한다.
무작위 초기값을 비교할 때는 `CATEGORY_HEAD_INIT_DIR=None`과 새 `RUN_ID`를 지정한다.
이 옵션이 추가되기 전에 생성한 run은 저장된 코드 해시와 일치하는 당시 버전에서 재개하거나 평가한다.

동일 코드의 터미널 실행은 다음과 같다.

```bash
python scripts/lora.py train --run-id lora_category_smoke_01 --category-head-init-dir runs/category_head_e5_large_fold0_20261106
python scripts/lora.py train --run-id lora_category_full_01 --full --category-head-init-dir runs/category_head_e5_large_fold0_20261106
python scripts/lora.py train --run-id lora_category_full_01 --full --resume
python scripts/lora.py evaluate --run-id lora_category_full_01
python scripts/lora.py export --run-id lora_category_full_01 --export-id encoder_e5_lora_category_01
```

`ranking_only` 비교는 노트북 VARIANT 또는 복사한 설정의 `category.enabled=false`로 실행한다.
동일 split/negative seed/epochs를 사용하고 별도 RUN_ID를 쓴다. 추후 0.03/0.1/0.3 등 loss weight를
탐색한다면 inner valid에서만 선택한다. 이번 노트북이 자동으로 하이퍼파라미터 탐색을 수행하지는 않는다.

## GPU 사용과 확인할 파일

학습 동안 터미널에서 `watch -n 1 nvidia-smi`를 확인한다. VRAM 비율 자체가 학습 효율은 아니다.
`train.jsonl`에 optimizer update당 시간, query 수, loss, category 깊이별 loss,
LoRA gradient norm, CUDA peak allocated/reserved MiB를 기록한다. tokenization과 검증 시간은
학습 update 처리량에서 분리해서 해석한다. `frozen_valid.json`, `history.json`의 seconds는 평가 시간이다.

기본 microbatch는 L4 24GB에서 시작할 보수적인 값이며 실제 대형 모델 VRAM 검증은 AWS smoke가 필요하다.
OOM이면 microbatch 1로 줄이고 effective batch 32는 유지한다. `encode_chunk_size`는 한 forward의
문서 수만 바꾸고 여러 chunk의 graph를 모두 유지하므로 단독 변경으로 메모리가 충분히 줄지 않을 수 있다.
여유가 있으면 microbatch 4/8을 **새 smoke run**으로 측정해 update 시간을 비교한다.
이 워크플로는 GPU batch 자동탐색을 구현했다고 주장하지 않는다.

`best.pt`는 inner 선택 모델, `last.pt`는 재개용 최근 저장 상태다. best가 epoch 0이면
학습으로 inner 성능을 개선하지 못해 frozen 모델을 선택했다는 뜻이다.
100 updates마다 그리고 매 epoch 검증 전후에 adapter/head, optimizer, scheduler, scaler,
Python/NumPy/Torch/CUDA RNG, epoch와 다음 데이터 위치를 저장한다.
검증 도중 중단되면 저장한 학습 상태에서 검증을 다시 실행한다. 재개 시 config/data/code identity를 확인한다.
외부에서 받은 신뢰할 수 없는 `.pt`를 이 loader로 읽지 않는다.

adapter와 category head는 각각 저장되며 tokenization 설정, taxonomy, config, split, 코드 사본도 보관한다.
재개에는 전체 run 폴더와 준비 데이터가 필요하다. `adapter/`만으로는 optimizer 상태를 복원할 수 없다.
최종 embedding export는 five-review 벡터를 모두 유지한다. BM25 결합, candidate cap과
cross-encoder 학습은 별도 후속 단계다. full train query를 모두 사용하는 최종 refit은 아직 이 노트북에 없다.

## 근거와 범위

E5의 prefix, 1024차원, token mean, 정규화, 512-token 입력은 [공식 model card](https://huggingface.co/intfloat/e5-large-v2)를 따른다.
LoRA 적용은 [PEFT API](https://huggingface.co/docs/peft/main/package_reference/lora),
checkpoint 방식은 [PyTorch 문서](https://docs.pytorch.org/docs/stable/checkpoint.html)를 참고했다.
카테고리 헤드, loss weight, negative 구성과 Top-2 group loss는 현재 과제를 위한 설계이며 특정 논문의 완전 재현이 아니다.
실행 검증 결과는 `reports/lora_e5_large_validation_20261105.md`에 별도로 기록한다.
