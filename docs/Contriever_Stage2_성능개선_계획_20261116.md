# Contriever Stage 2: 강한 miner로 dense retriever 성능 높이기

갱신 2026-11-16 KST. Stage 2 miner와 학습 CLI가 구현됐다. 실제 Contriever GPU smoke와 본학습은 학교 서버에서 실행한다.

목표는 cross-encoder에 전달하기 전의 검색 성능을 최대한 높이는 것이다. 성능에 도움이 되는 변경을 함께 적용하고, 가장 좋은 checkpoint와 miner를 다음 round로 이어간다. 원인별 대조 학습을 필수 단계로 두지 않는다.

**Epoch 5 Contriever MaxSim + BM25 → weighted RRF로 후보 결합 → 여러 출처의 hard negative → Contriever 재학습 → 다음 round에서 dense 순위 갱신.** 첫 Stage 2는 별도 학습이 필요 없는 rank fusion으로 진행한다.

## 1. 이번 설계의 근거

이전 [결과 진단](../reports/contriever_stage2_diagnostics_20261116.json)에서 epoch 5의 R@200은 92.65%, epoch 8은 91.50%였다. 따라서 기본 가중치는 epoch 5 `best.pt`를 쓴다. 현재 dense는 단일 pooled vector 검색이 아니라 공유 Contriever의 token MaxSim + 리뷰 Top-3 late interaction이다.

이번에는 저장된 MaxSim Top-300과 BM25 Top-100으로 rank fusion을 추가 계산했다. 동일 validation 2,000개에 대해 `c ∈ {20,60}`, BM25 weight `w ∈ {0.1,0.2,0.3,0.4,0.5}`의 10개 저비용 조합을 검색했다.

| 방법 | R@10 | R@100 | R@200 |
|---|---:|---:|---:|
| Epoch 5 MaxSim | 54.05% | 87.35% | 92.65% |
| MaxSim 180 + BM25 신규 20 | — | — | 93.50% |
| **Weighted RRF, c=20 / BM25 weight=0.2** | **56.50%** | **89.35%** | **93.75%** |

사용한 식은 `score = 0.8/(20 + dense_rank) + 0.2/(20 + bm25_rank)`이며 해당 source의 저장 목록에 없는 항은 0이다. Rank는 1-based, score 동률은 catalog 순서로 처리했다. 이는 raw score의 80:20 min-max fusion과 다른 방식이다. Dense300 ∪ BM25100 전체의 gold coverage는 **96.00%**, 후보 수는 최대 400개다. 96.00%를 R@200으로 해석하지 않는다.

이 결과는 같은 validation에서 가중치를 고른 **development 탐색 결과**다. 각 검색의 Top-500을 사용한 성능은 추후 측정한다. [Miner 설계 보조 분석](../reports/contriever_stage2_miner_design_20261116.json)

기존 E5 기반 MLP/GNN 결과는 그 실험의 후보와 split에서 측정한 값이다. 현재 Contriever는 이미 BM25를 결합하는 것만으로 R@100과 R@200이 개선됐으므로, 먼저 이 구성으로 negative를 채굴하고 dense를 재학습한다. [이전 GNN 실험 결과](../runs/gnrr_catalog_20261107/summary.json)

## 2. 강화할 대상과 선택 지표

두 개의 best를 따로 보관한다.

1. **Best dense**는 Contriever MaxSim 단독으로 전체 catalog에서 측정한 R@200이 가장 높은 checkpoint다.
2. **Best pre-cross-encoder system**은 Contriever와 BM25를 결합한 뒤 고유 상품 200개를 반환했을 때 Candidate R@200이 가장 높은 구성이다.

현재 저장 설정의 K=200을 유지하고 R@100/50/10도 함께 본다. 후속 예산이 K=100으로 확정되면 fusion 및 checkpoint의 primary를 R@100으로 바꾼다. Mining용 합집합과 cross-encoder에 전달할 후보 예산은 별도로 설정한다.

첫 목표는 dense 자체의 92.65%를 개선하고, 함께 사용 가능한 pre-cross-encoder 검색도 현재 탐색한 93.75%보다 높이는 것이다. 목표값을 보장하거나 특정 %p 상승을 예상하지 않는다.

## 3. 넓고 다양한 mining 후보 생성

### 3.1 Round마다 현재 best dense로 전체 검색

- Current MaxSim Top-500.
- 동일 제공 데이터와 기존 tokenizer/config를 쓰는 BM25 Top-500. 데이터와 필터가 동일한 round 사이에서 BM25 순위를 재사용한다.
- 먼저 두 목록을 합치며 고유 후보 수는 최대 1,000개다. 각각의 rank, score, source flag를 보관한다.
- 저장된 baseline에는 dense300/BM25100만 있으므로 **Top-500은 새로 검색해야 한다**. 기존 후보를 재정렬한 결과로 대체할 수 없다.
- Train mining에서는 query 자신의 gold와 기존 validation gold 2,000개를 negative 후보에서 제외한다. 필터 뒤에도 충분한 깊이가 남도록 적격 상품 대상으로 Top-500을 채운다.
- Validation/test에서는 정답 삽입·정답 기반 필터·gold category를 사용하지 않는다. 제공된 전체 catalog에서 정상 검색한다.

## 4. Weighted RRF로 hybrid miner 구성

`c=20`, BM25 가중치 `0.2`를 시작값으로 쓴다. 새 Top-500 결과에서 실제 후보 예산의 Recall을 확인하고 필요하면 소수의 가중치만 다시 계산한다. RRF 순위는 학습 쿼리의 hybrid negative를 선택하고, validation/test에서 cross-encoder에 전달할 후보를 고르는 데 사용한다. 학습에서는 MaxSim 단독 오답과 BM25 단독 오답도 각 출처에서 샘플링한다.

**MLP는 후보 합집합에는 정답이 충분히 들어오지만, RRF로 Top-200을 고를 때 정답을 자주 떨어뜨리는 경우에 다시 검토한다.** 합집합에 정답이 적다면 검색 깊이와 후보 출처를 먼저 조정한다. 상품 이웃 확장이나 GNN은 그 뒤에 검토할 수 있다.

## 5. 쿼리당 negative 31개를 목표로 학습

이전 본학습에서 GPU 메모리가 충분히 남았다는 관찰을 반영해, 첫 round의 목표를 **positive 1 + negative 31, 총 32개 상품**으로 올린다. Current student가 틀리는 후보, 강한 miner가 새로 찾은 경쟁 상품, 검색 순위 경계에 있는 경쟁 상품에 추가 슬롯을 배정한다.

기존 listwise CE에서는 높은 점수를 받은 negative가 더 큰 gradient를 받는다. 온도 0.05에서 gold보다 점수가 0.05 낮은 후보는 gold 대비 softmax 분자 비율이 약 0.37이고, 0.20 낮은 후보는 약 0.018이다. 추가 슬롯에 학습 신호가 있는 후보를 넣어야 계산량 증가가 의미 있다. Dense passage retrieval에서도 negative를 늘려 개선된 구간과 수익이 줄어든 구간이 함께 관측됐다. [RocketQA, §4.2.2](https://aclanthology.org/2021.naacl-main.466/)

| Source | 기본 31개 | 대안 23개 | 대안 15개 | 샘플링 |
|---|---:|---:|---:|---|
| Current student hard | 8 | 6 | 4 | 현재 MaxSim의 높은 오답. Top-100에서 비복원 추출 |
| Hybrid RRF hard | 8 | 6 | 4 | 합친 순위 상위 100의 오답. 일부는 student와 공통 hard, 일부는 student가 놓친 후보 |
| Exact same-path | 6 | 4 | 3 | 다른 train gold 상품 중 같은 leaf를 현재 MaxSim으로 채점한 상위 후보 |
| Lexical hard | 4 | 3 | 2 | BM25 상위 후보에서 앞 source와 중복되지 않는 상품 |
| Medium | 4 | 3 | 1 | Current student 또는 miner 101–500위. 가능한 경우 cutoff K 주변에서 먼저 샘플링 |
| Random | 1 | 1 | 1 | 적격 catalog에서 균등 추출 |

Same-path → lexical → current student → miner → medium → random 순서로 deduplicate하고 pool의 후속 순위에서 quota를 채운다. Miner quota의 절반은 가능한 경우 student Top-200 안에서, 나머지 절반은 그 밖에서 뽑는다. 해당 구간이 부족하면 같은 miner source의 다음 후보로 채우고 기록한다. Rank 구간은 positive/validation-gold 제거 후의 적격 순위로 정의한다. 실제 source별 개수, score margin과 source별 negative softmax mass를 train probe에서 기록한다. 모든 pool은 모델·config·query/catalog 순서·split hash로 고정한다.

Same-path 전체를 positive로 바꾸거나 다른 ID의 높은 score만으로 false negative라고 단정하지 않는다. 정답은 exact item ID 한 개다. 중복·모호한 상품은 로컬 aggregate로 점검하되 임의 relabel이나 검증되지 않은 threshold 제거는 하지 않는다.

**31개 구성을 12GB 서버에서 먼저 smoke**한다. 리뷰 5개와 상품 32개를 최대 길이로 구성해 forward/backward를 확인한다. 실제 배치로도 몇 차례 optimizer update를 실행해 AdamW 상태가 생성된 뒤의 peak allocated/reserved VRAM과 초/query를 기록한다. 현재 Stage 1의 max-length smoke는 상품 8개를 고정해 사용하므로 Stage 2의 group 크기를 반영해야 한다. 메모리나 실행 시간이 제약이면 23개, 이어서 15개 구성을 확인한다. 이 과정은 용량 확인이며 본학습은 선택한 한 구성으로 시작한다.

`encode_chunk=8`에서 상품 32개를 네 번에 나눠 인코딩하고, 점수 32개를 모아 CE를 한 번 계산한다. Backward까지 여러 chunk의 graph가 남으므로 chunk 크기만으로 전체 메모리를 추정할 수 없다. Stage 1의 상품 8개 대비 쿼리당 상품 인코딩과 MaxSim 비교 횟수는 4배다. 리뷰 5개의 인코딩은 쿼리당 한 번이므로 총 학습 시간은 실제 smoke에서 잰다. Effective batch 32는 쿼리 기준이며 각 쿼리의 CE에 들어가는 상품 수와 독립적이다.

## 6. Dense retriever 업데이트

첫 round의 loss는 다음으로 정한다.

`L = CE(S_MaxSim / 0.05, gold) + 0.03 L_query_path + 0.03 L_doc_path`

Query/doc category weight를 모두 **0.1→0.03**으로 줄인다. Stage 1의 category 구조를 약하게 유지하면서, 이번 phase에서는 구체적인 상품 구별을 더 학습하려는 시작값이다. 0.03이 최적이라는 측정 근거는 아직 없다. Weight 0.1/0/0.03의 별도 full-training 대조군을 반드시 돌리지는 않는다. 로그와 retrieval 결과가 나쁘면 다음 round recipe를 조정한다.

- 공유 LoRA r8/alpha16, token projection 128, 리뷰 192 / 상품 384, MaxSim 리뷰 Top-3는 첫 round에서 유지한다.
- Epoch 5 가중치를 warm start하고 새 AdamW로 시작한다. LoRA LR 1e-5, projection/head LR 1.5e-4, weight decay 0.01, effective batch 32, microbatch 1, gradient checkpointing.
- 한 round 기본값은 **6 epoch**이며 처음부터 해당 일정으로 warmup/linear decay를 계산한다. 초기 가중치와 0.5 epoch마다 full validation을 수행한다. 더 오래 학습하려면 새 round를 시작할 때 `--epochs 8`처럼 전체 epoch 수를 지정한다. Epoch 수를 지정해 시작한 run은 재개할 때 같은 값으로 실행한다.
- Ranking은 projection과 shared LoRA로, 두 category loss는 각각의 head와 shared LoRA로 전달한다. 학습 후보는 해당 round의 고정 pool에서 뽑고, 상품 점수는 현재 student가 계산한다.
- 기본 group 32에서는 final score가 `[B,32]`이며 gold column은 0이다. Positive/negative score는 모두 현재 student에서 gradient를 유지해 다시 계산한다.
- 추가 clipping, 임의 길이 penalty, 새 normalization은 기본에 넣지 않는다. Mining의 pooled cosine과 ranking의 token cosine을 혼동하지 않는다.

Hybrid 점수는 negative 선택에 사용한다. Contriever는 정답과 샘플된 오답의 순위를 학습하므로 BM25 결합으로 추가된 경쟁 상품도 구별하는 신호를 받는다.

## 7. Round별 실제 진행 순서

| 순서 | 수행할 작업 | 다음 단계에 넘길 것 |
|---|---|---|
| 1. Miner 준비 | Epoch 5 MaxSim Top-500과 BM25 Top-500 생성, weighted RRF 적용 | Hybrid 순위와 train용 negative pool |
| 2. Dense round 1 | 위 pool, category 0.03/0.03, 메모리에 맞는 group 크기로 기본 6 epoch | Best dense checkpoint와 전체 ranking 결과 |
| 3. Miner 갱신 | Best dense로 전체 검색, 저장된 BM25 순위와 다시 결합 | 현재 모델에 맞는 새 negative pool |
| 4. Dense round 2 | Round 1 best에서 이어서 학습 | 새로운 best dense와 best hybrid system |
| 5. 마무리 | 계속 개선되면 round 3; 정체되면 성공한 검색 경로를 고정 | Cross-encoder용 최종 Top-K |

같은 round 안에서는 miner가 고정된다. Round 종료 후 채택한 best로 새 pool을 생성한다. Mid-epoch checkpoint에서 optimizer/scheduler/RNG를 복원하는 resume과, 새 round에서 새 recipe로 warm start하는 작업을 구분한다. Split seed 42는 계속 고정하고 train sampling seed·round ID는 따로 기록한다.

최초 계획은 2 rounds다. 각 round에서 best dense와 best pre-CE system 중 어느 쪽도 개선되지 않는 상태가 두 round 연속이면 현재 best로 마무리한다. 사소한 양의 변동 하나만으로 긴 추가 round를 자동 실행하지 않고, new-hit/new-miss와 실행 비용을 함께 확인한다. 0.5%p 상승이나 통계적 유의성을 필수 채택 문턱으로 두지는 않는다.

## 8. 평가와 구현 시 확인할 부분

필수 결과는 다음 세 층으로 기록한다.

1. **후보 합집합의 coverage**는 MaxSim Top-500과 BM25 Top-500의 합집합에 gold가 있는 비율이다.
2. **Hybrid Candidate Recall@100/200**은 RRF로 실제 예산에 맞춰 선택한 후보의 회수율이다. 합집합 밖 gold도 실패로 포함한다.
3. **Contriever 단독 full-catalog R@10/50/100/200/300**으로 재학습 자체의 개선을 확인한다.

Stage 2 전용 CLI는 `scripts/contriever_maxsim_stage2.py`를 사용한다. Stage 1의 검색 점수와 학습 루프를 공유하며, Stage 2 설정과 checkpoint는 별도 경로에 둔다.

Full train MaxSim mining은 18,000×50,000=9억 query-product 점수다. Top-500 저장과 RRF 결합에 앞서 전체 MaxSim scoring이 주된 비용이다. 12GB smoke와 대표 subset의 end-to-end 시간을 먼저 잰다.

모든 수치는 반복 사용한 development validation에 대한 것이다. 최종 cross-encoder의 Recall@10은 아직 측정하지 않았다. 기존 E5 기반 GNN 성능은 현재 모델의 성능 예측값으로 사용하지 않는다.

## 9. 방법론 참고

- [ANCE](https://arxiv.org/abs/2007.00808): 현재 retriever에 맞춰 corpus negative를 갱신하는 근거. 이 설계는 50k exact MaxSim과 round 경계 갱신을 사용한다.
- [Hybrid fusion 분석](https://arxiv.org/abs/2210.11934): lexical/dense 결합과 fusion 설정의 중요성. 특정 fusion이나 문헌상의 개선 폭이 이 데이터에도 성립한다고 가정하지 않는다.

## 10. 서버 실행

프로젝트 루트에서 실행한다. 기존 서버용 데이터와 BM25 기준 run에 더해 새 CLI, 새 config와 최신 `src/review_matching/`이 필요하다. 기본 초기화에는 `runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz`가 필요하다. 이미 압축을 푼 epoch-5 `best.pt`를 쓰려면 `--init`에 경로를 지정한다. Stage 1에서 내보낸 개별 `.pt`는 같은 디렉터리의 `config.json`과 `inputs.json`으로 검증한다.

```bash
python scripts/contriever_maxsim_stage2.py --check-data
python -u scripts/contriever_maxsim_stage2.py --smoke --run-id contriever_stage2_smoke31
python -u scripts/contriever_maxsim_stage2.py --run-id contriever_stage2_round1
```

Smoke는 기본적으로 학습 4개와 검증 4개 쿼리에서 2회 업데이트를 수행하며, CUDA에서는 최대 길이의 리뷰 5개와 상품 32개로 backward도 확인한다. VRAM이 부족하면 `--negative-count 23` 또는 `15`로 새 smoke를 실행한다. 본학습의 기본 6 epoch는 18,000개 학습 쿼리와 effective batch 32 기준 3,378회 업데이트다.

```bash
python -u scripts/contriever_maxsim_stage2.py --run-id contriever_stage2_round1 --resume
python -u scripts/contriever_maxsim_stage2.py --run-id contriever_stage2_round2 \
  --init runs/contriever_stage2_round1/best.pt
```

오버라이드한 `--epochs`, `--negative-count`, `--device`, `--catalog-device`는 재개할 때 같은 값을 사용한다. `last.pt`는 학습 상태 복원용이고, `best.pt`와 `best_hybrid.pt`는 각각 단독 dense와 RRF 후보 기준으로 선택한 가중치다. 두 best는 해당 `validation_*.npz`를 가리킨다. `mining.npz`에는 초기 checkpoint에서 만든 고정 train pool이 있고 `summary.json`에는 모든 평가가 들어간다.

## 11. 기존 negative pool을 사용하는 풀 파인튜닝

`configs/contriever_maxsim_stage2_full.json`은 Stage 1 epoch 5의 LoRA를 Contriever backbone에 병합하고 전체 encoder를 LR `1e-6`으로 학습한다. 기존 Stage 2의 projection, category loss, seed, effective batch 32와 후보 샘플링을 사용한다. 100 update에서 중간 평가하고 281 update(8,992쿼리) 평가 후 종료한다. LR 일정의 길이는 281 update이므로 이전 6 epoch LoRA 결과와 비교할 때 이 차이를 고려한다.

서버 프로젝트 루트에서 사용할 GPU를 확인하고, 같은 GPU 설정으로 아래 명령을 실행한다. `--init`은 기존 Stage 2와 같은 Stage 1 epoch 5 파일을 지정한다.

```bash
nvidia-smi
INIT=runs/contriever_maxsim_chunk8_eval16/best.pt
SOURCE=runs/contriever_stage2_round1
CONFIG=configs/contriever_maxsim_stage2_full.json

python -u scripts/contriever_maxsim_stage2.py --config "$CONFIG" \
  --init "$INIT" --run-id contriever_stage2_full_smoke --smoke

python -u scripts/contriever_maxsim_stage2.py --config "$CONFIG" \
  --init "$INIT" --mining-from "$SOURCE" --run-id contriever_stage2_full_pilot
```

본학습의 `mining_reused` 로그는 기존 후보 배열을 복사했다는 뜻이다. 소스 디렉터리에는 `config.json`, `inputs.json`, `catalog_ids.json`, `weights_initial.pt`, `mining.npz`가 필요하다. 경로가 없다면 `contriever_stage2_round1_stopped.tar.gz`를 `runs/`에 풀어서 복구한다. `--smoke`는 작은 검증용 카탈로그에서 backward, optimizer step, 검색을 실행한다.

```bash
python -u scripts/contriever_maxsim_stage2.py --config "$CONFIG" \
  --run-id contriever_stage2_full_pilot --resume
```

풀 파인튜닝의 `best.pt`와 `best_hybrid.pt`에는 전체 encoder와 head 가중치가 저장된다. 검증 기준점은 Stage 1 epoch 5의 dense R@200 92.65%, hybrid R@200 93.80%다.
