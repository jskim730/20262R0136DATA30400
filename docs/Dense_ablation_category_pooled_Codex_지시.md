# Codex 작업 지시: Dense Stage 1 ablation 두 개 (category loss 끄기, pooled 점수)

작성 2026-12-04. 목적은 보고서용 설계 근거다([파이프라인_설계근거_dense_reranker.md](파이프라인_설계근거_dense_reranker.md) §2.3, §2.4의 빈 칸). **최종 파이프라인은 바꾸지 않는다.** 두 팔 모두 기존 Stage 1 epoch 5와 비교하는 보고용 실험이다.

## 0. 지켜야 할 규칙 (AGENTS.md)

- `git push`나 그와 같은 원격 코드 업데이트를 하지 않는다. 로컬 수정과 검증은 해도 된다.
- `data/raw/`와 `reference/`의 원본은 수정하지 않는다. 실행 전에 `data/source_manifest.json`으로 검증한다. 리뷰 본문, 요약, 재작성 리뷰를 로그나 도구 출력에 찍지 않는다.
- 공통 구현은 `src/review_matching/`에 둔다. 경로는 프로젝트 루트 기준으로 해석한다.
- 기존 run, 결과, seed를 덮어쓰지 않는다. 새 run ID를 쓴다.
- **기존 MaxSim 경로의 동작과 기존 config의 identity(fingerprint)를 바꾸지 않는다.** 새 설정 키는 없을 때 기존 동작이 되도록 한다.
- TITAN 업로드와 실행은 사용자가 이 두 run에 한해 지시했다. 공유 계정이므로 다른 사람의 폴더나 tmux 세션은 건드리지 않는다.

## 1. 기준선 (비교 대상)

- 아카이브: `runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz` (SHA-256 `58add850…`, `reports/contriever_stage2_diagnostics_20261116.json`에 멤버 해시가 있다)
- 학습 환경: aikusrv03 TITAN Xp 1장, **FP32**, 4,504 updates, 8 epoch 스케줄
- **기준 config는 아카이브 안의 `runs/contriever_maxsim_chunk8_eval16/config.json`이다.** 저장소의 `configs/contriever_maxsim_server.json`과는 `training.encode_chunk`(8 대 2)와 `evaluation.encode_batch`(16 대 8)가 다르다. 두 팔은 아카이브 config에서 **한 항목만** 바꾼 config를 쓴다.
- 비교 파일: 아카이브의 `validation_02.npz`, `validation_04.npz`, `validation_05.npz` (val 2,000 쿼리별 gold rank), `frozen.npz`

| 기준 epoch 5 (val 2,000) | R@10 | R@100 | R@200 | R@300 |
|---|---:|---:|---:|---:|
| MaxSim, λ=0.1 | 54.05 | 87.35 | 92.65 | 94.75 |

## 2. 두 팔

| 팔 | GPU | 기준 config에서 바꾸는 것 | 나머지 |
|---|---|---|---|
| **A: category loss 끄기** | 물리 GPU 1 | `category.query_weight = 0`, `category.doc_weight = 0` | 모두 동일 |
| **B: pooled 점수** | 물리 GPU 2 | `scoring = "pooled"` (새 키) | 모두 동일. λ=0.1 유지 |

공통 조건:
- `--until-epoch 5`로 실행한다. 스케줄은 `max_epochs=8` 그대로 두어 epoch 1~5의 학습률이 기준과 같게 한다. `evaluation.epochs`도 바꾸지 않는다. 평가는 2, 4, 5에서 일어난다.
- seed 42, split, 데이터, curriculum, negative 수, τ=0.05, LoRA, LR, effective batch 32, FP32(`precision: auto`는 TITAN에서 FP32)를 모두 같게 둔다.
- epoch 4 모델로 만드는 MaxSim/global/same-path pool은 **각 팔이 자기 epoch 4 모델로 새로 만든다.** 그래야 각 팔이 자기 curriculum을 일관되게 따른다. 기준 run의 `maxsim_pool.npz`를 재사용하지 않는다.

### 2.1 팔 A 구현 메모

- 설정 변경만으로 된다([contriever_maxsim_training.py:127](../src/review_matching/contriever_maxsim_training.py) 가중치).
- category head의 forward는 **그대로 계산한다.** 건너뛰면 dropout 난수 소비가 달라져 기준과 샘플링 경로가 어긋날 수 있다. loss 가중치만 0이다.
- 로그의 `query_ce`, `doc_ce`는 계속 기록된다. gradient에는 기여하지 않는다는 점을 summary에 적는다.

### 2.2 팔 B 구현: `scoring = "pooled"`

정의(고정):
- 같은 backbone, LoRA, 128차원 projection을 쓴다.
- 리뷰 r과 상품 d의 벡터는 **L2 정규화한 토큰 벡터를 유효 토큰(content mask)으로 평균한 뒤 다시 L2 정규화**한 것이다. 마스킹 규칙은 MaxSim과 같다. 경계 토큰과 padding은 빼고 `[UNK]`와 구두점은 넣는다.
- 리뷰 점수 `p(r,d) = cos(v_r, v_d)`. 상품 점수는 기존과 같은 **Top-3 리뷰 평균**이다.
- loss, τ, negative, category loss는 변경하지 않는다.

적용 범위: 점수가 쓰이는 모든 곳이 같은 scorer를 거쳐야 한다.
1. 학습 loss: [contriever_maxsim_model.py](../src/review_matching/contriever_maxsim_model.py)의 `losses_for_rows`
2. epoch 4 hard negative mining: [contriever_maxsim_search.py](../src/review_matching/contriever_maxsim_search.py)의 `mine`. global pool의 재채점과 same-path 채점 모두.
3. val 전체 카탈로그 평가: 같은 파일의 `evaluate`와 model의 `score_tile` / 카탈로그 캐시. `frozen_search`는 frozen 모델용이므로 바꾸지 않는다. pooled는 상품당 벡터 하나라 캐시가 `[50000,128]`로 작아진다.

구현 지침:
- `config.get("scoring", "maxsim")`으로 분기한다. 기존 config에는 키를 추가하지 않는다. 그래야 기존 run의 identity와 재개가 그대로 유지된다. `validate_config`에서 허용값을 `{"maxsim","pooled"}`로 검사한다.
- MaxSim 경로의 코드와 수치는 바꾸지 않는다. pooled 함수는 따로 둔다(예: `maxsim.py` 옆에 `pooled_scores`).
- 체크포인트 identity에 scoring 값이 들어가게 한다. config fingerprint에 포함되므로 자동으로 된다.

### 2.3 frozen pool 재사용 (두 팔 공통)

`frozen.npz`(frozen pooled Contriever의 train dense 순위와 val gold rank)는 두 팔 모두에서 기준과 같은 값이어야 한다. frozen 모델은 학습 설정과 무관하기 때문이다. 그런데 `frozen_results`는 run 전체 config의 identity로 검사하므로, 설정을 바꾸면 다시 계산된다. 기존 실행에서는 frozen 단계가 수 시간 걸렸다.

- `--frozen-from <기준 run 디렉터리>` 옵션을 추가한다. 다음 항목이 기준 run config와 **모두** 같을 때만 복사를 허용한다: `seed`, `data_dir`, `data_manifest_sha256`, `split_sha256`, `validation_count`, `bm25_run`, `model_id`, `revision`, `product_fields`, `query_length`, `doc_length`, `mining`, `evaluation.select_k`, 그리고 `inputs.json`.
- 복사한 파일의 원본 SHA-256과 새 identity를 run의 `execution.json`에 기록한다. 새 identity로 다시 저장할 때 `dense`, `gold_ranks`, `query_rows` 배열이 바이트 단위로 같은지 검사한다.
- 기준 run 디렉터리는 아카이브를 **새 폴더에 풀어서** 쓴다. 기존 run 폴더를 수정하지 않는다.

## 3. 테스트와 smoke

로컬(CPU):
1. 기존 단위 테스트가 모두 통과한다(`.venv\Scripts\python.exe -m unittest discover tests`; pytest는 없다).
2. 새 테스트:
   - MaxSim 경로의 점수가 변경 전과 같다(고정 텐서 회귀 테스트).
   - pooled 점수가 수동 계산(마스크 평균 → 정규화 → cos → Top-3)과 일치하고, shape이 `[B,C]`이며 padding에 영향받지 않는다.
   - `scoring` 키가 없는 config의 fingerprint가 변경 전과 같다.
   - `--frozen-from`이 필드가 하나라도 다르면 거부하고, 같으면 배열을 그대로 보존한다.
3. CPU smoke: 두 팔 모두 `--smoke`로 curriculum 세 단계, mining, 평가, 체크포인트, 재개를 확인한다.

TITAN(각 GPU에서):
4. `--smoke`로 학습 peak VRAM을 확인한다(12GB). pooled 팔은 카탈로그 캐시가 작아진 것을 확인한다.

## 4. TITAN 실행

- 서버: aikusrv03, 학교 VPN 필요. SSH: `ssh -o BatchMode=yes -o IdentitiesOnly=yes -i ~/.ssh/aikusrv04_ed25519 aikusrv03`
- 환경: `source ~/anaconda3/etc/profile.d/conda.sh && conda activate contriever-maxsim` (torch 2.7.1+cu118)
- 작업 폴더: `~/aiku/cont/` 아래에 **새 폴더**를 만든다(예: `dense_ablation_20261204`). 기존 Stage 1 폴더(`~/aiku/cont/contriever_maxsim`)는 데이터와 HF 캐시를 읽기 전용으로 참조만 한다. 존재 여부는 먼저 확인한다.
- 코드는 `dist/`에 patch zip을 만들어 올린다. 런처 스크립트는 `logs/`에 둔다. zip과 런처의 SHA-256을 기록한다.
- GPU는 UUID로 노출한다. 팔 A는 물리 GPU 1, 팔 B는 물리 GPU 2이고, 프로세스 안에서는 `cuda:0`이다. 실행 전에 `nvidia-smi`로 두 GPU가 비어 있는지 확인한다. 다른 사람이 쓰고 있으면 멈추고 사용자에게 알린다.
- tmux 세션 이름: `dense-abl-a`, `dense-abl-b`
- run ID: `contriever_abl_nocat_e5_20261204`, `contriever_abl_pooled_e5_20261204`
- 명령 형태(인자는 실제 CLI에 맞춘다):

```bash
export CUDA_VISIBLE_DEVICES=<GPU1 UUID>
python -u scripts/contriever_maxsim_server.py --config configs/contriever_abl_nocat.json \
  --run-id contriever_abl_nocat_e5_20261204 --until-epoch 5 --catalog-device gpu \
  --frozen-from <기준 run 폴더> 2>&1 | tee logs/contriever_abl_nocat_e5_20261204.log
```

- 예상 소요: 팔마다 약 13~15시간(기준 실측 epoch당 2.4~2.5h, 평가 1회 약 1h). 두 팔은 동시에 실행한다. 중단되면 같은 run ID에 `--resume`을 붙인다.
- 완료 후 `config.json`, `execution.json`, `summary.json`, `validation_0{2,4,5}.npz`, `epoch_05.pt`, `maxsim_pool.npz`(또는 pooled pool), 로그를 로컬 `runs/`로 가져오고 해시를 검증한다.

## 5. 평가와 해석 (사전등록, 결과 보기 전에 고정)

- 지표: val 2,000, 전체 카탈로그 50,000. R@10/50/100/200/300, MRR@10.
- 비교: 각 팔의 epoch 2, 4, 5를 기준의 같은 epoch와 **query-paired bootstrap**(seed 42, 10,000회)으로 비교한다. new hits / new misses와 95% 구간을 보고한다.
- 주 지표는 **epoch 5의 R@200**이다(파이프라인의 checkpoint 선택 지표). 보조 지표는 R@10이다.
- 해석 규칙:
  - |Δ| ≥ 1pp이고 95% 구간이 0을 제외하면: "효과 있음"으로 보고한다.
  - 그 밖은 "seed 1개 조건에서 측정 가능한 차이 없음"으로 보고한다.
  - 이 실험 결과로 파이프라인, checkpoint, 하이퍼파라미터를 바꾸지 않는다.
- 학습 seed가 하나라는 한계를 결과와 함께 적는다.
- 진단(보조): 팔 A는 Top-1 오답 중 gold와 같은 leaf 비율. 기준은 70.15%이고, 기존 진단과 같은 방식으로 계산한다. 팔 B는 Top-200 누락 수와 gold rank 구간 분포.

## 6. 산출물

1. 코드와 테스트: `src/review_matching/`, `tests/`, 새 config 두 개(`configs/contriever_abl_nocat.json`, `configs/contriever_abl_pooled.json`)
2. 비교 스크립트와 결과: `reports/dense_ablation_category_pooled_<날짜>.json`. 기준·팔별 지표, paired 비교, 입력 해시를 담는다.
3. `reports/experiments.csv`에 두 행을 추가한다. `local_recall_at_10`은 epoch 5 값이고, Kaggle은 비운다.
4. 이 문서 끝에 "결과" 절을 추가한다(표와 해석 규칙 적용 결과).
5. 최종 보고에 다음을 적는다: 바뀐 파일, 테스트 결과, 서버 경로와 run ID, 실제 소요 시간, 미완료 항목.

## 결과

검증 쿼리 2,000개, 전체 카탈로그 50,000개. 학습 seed는 42 한 개다.

| 조건 | Epoch | R@10 | R@50 | R@100 | R@200 | R@300 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 기준 | 2 | 43.90 | 69.95 | 80.10 | 89.05 | 92.00 | 24.56 |
| A | 2 | 43.25 | 69.40 | 80.70 | 88.80 | 91.75 | 24.40 |
| B | 2 | 40.60 | 67.10 | 77.95 | 84.75 | 89.20 | 20.95 |
| 기준 | 4 | 42.75 | 66.60 | 77.65 | 85.30 | 88.25 | 23.91 |
| A | 4 | 43.10 | 67.10 | 76.50 | 84.15 | 87.40 | 24.20 |
| B | 4 | 41.40 | 65.00 | 74.80 | 82.65 | 86.50 | 22.23 |
| 기준 | 5 | 54.05 | 78.35 | 87.35 | 92.65 | 94.75 | 31.36 |
| A | 5 | 54.25 | 78.65 | 86.60 | 91.80 | 94.30 | 31.30 |
| B | 5 | 48.40 | 72.60 | 81.85 | 88.95 | 91.60 | 26.90 |

| 팔 | Epoch 5 지표 | Δ pp | 95% 구간 pp | New hits | New misses | 판정 |
|---|---|---:|---|---:|---:|---|
| A | recall@200 | -0.85 | [-1.45, -0.25] | 10 | 27 | seed 1개 조건에서 측정 가능한 차이 없음 |
| A | recall@10 | +0.20 | [-0.85, +1.25] | 61 | 57 | seed 1개 조건에서 측정 가능한 차이 없음 |
| B | recall@200 | -3.70 | [-4.90, -2.50] | 38 | 112 | 효과 있음 |
| B | recall@10 | -5.65 | [-7.55, -3.85] | 123 | 236 | 효과 있음 |

팔 A의 Top-1 오답 중 카테고리가 알려진 824개에서 gold와 같은 leaf는 582개였다. 기준은 794개 중 557개였다.
팔 B의 Top-200 누락은 221개였다. 기준은 147개였다.

epoch별 paired 비교, gold rank 분포 및 SHA-256은 [비교 결과](../reports/dense_ablation_category_pooled_20261204.json)에 기록했다.
