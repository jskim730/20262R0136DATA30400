# LambdaMART 기준선과 MLP ranking head

현재 기본 입력은 `data/processed/`의 확정 전처리 데이터다. 먼저
`python scripts/preprocess.py`로 생성·검증한다. 원본 E5 벡터와 기존 raw 후보 캐시·학습
결과는 과거 기록으로 보존하며 새 입력과 섞어 쓰지 않는다. 새 전체 인코딩은 다음과 같다.

```bash
python scripts/encode.py --config configs/encoder_e5_large_v2.json --gpu-config configs/encoder_gpu.json --full --run-id encoder_e5_large_processed
```

현재 config는 이 run의 `encoder_artifacts.json`을 사용한다. 아래 과거 run 경로나 성능은
당시 입력 조건의 기록이며 새 전처리 데이터의 결과가 아니다. 후보 캐시와 학습 결과도
새 run으로 재생성해야 한다. 원본·이전 결과는 덮어쓰지 않는다.

새 baseline의 개별 리뷰 벡터는 1024차원이다. 아래 768차원 표기는 이전 Base 조건의 설명이며
코드는 실제 embedding dimension을 읽는다. E5-large 인코딩은
`03_e5_large_embeddings.ipynb`에서 수행한다. 집계 방식은 후속 실험으로 결정하며,
이 문서의 기존 Top-2 기반 후보/feature 설정을 새 최종 방법으로 선택한 것은 아니다.

이 단계는 **E5를 고정하고 LTR ranker/head를 학습**한다. E5 backbone 자체의
ranking fine-tuning은 수행하지 않는다. 기존 BM25, E5 Top-2 결과와 임베딩은 보존한다.
MLP를 추가했다는 이유만으로 backbone fine-tuning이나 과제의 해당 항목 충족을 확정하지 않는다.
과제에서 backbone 업데이트가 필요한지는 별도 확인하고, 필요하면 다음 단계로 분리한다.

공통 구현은 `src/review_matching/ltr_*.py`, **AWS MLP 전용 CLI는 `scripts/mlp.py`**,
로컬 CPU 전용 CLI는 `scripts/lambdamart.py`, AWS 실행 노트북은
`notebooks/05_ltr_experiments.ipynb`다. Kaggle 업로드나 GitHub push는 실행하지 않는다.

## 비교할 실험

| 순서 | 이름 | 변경 사항 | 판단할 내용 |
|---|---|---|---|
| 참조 | dense / bm25 / rrf | E5 Top-2, 기존 최선 BM25, equal RRF(k=60) | 학습 전 검색/결합 기준 |
| 1 | lambda_base | LightGBM LambdaMART, 31 leaves, NDCG truncation 13 | 기본 학습 ranker |
| 2 | lambda_small | leaves만 15로 변경 | 작은 모델의 일반화/시간 |
| 3 | mlp_features | 동일 19개 feature → 128 → 64 → 1 | 같은 정보에서 tree 대 MLP |
| 4 | mlp_interaction | 공유 768→128 projection + 리뷰별 learned cosine 5개 | 임베딩 공간 조정의 추가 이익 |
| 5 | mlp_lambda | 4의 loss만 NDCG@10 가중 pairwise로 변경 | top-10 강조 효과 |
| 6 | mlp_hardmix | 4의 학습 후보만 정답+127 negative로 변경 | 시간/성능 trade-off |

LambdaMART 1·2는 로컬 CPU에서 실행한다. AWS에서는 MLP 3–6만 실행한다.
처음에는 같은 fold 0에서 3·4를 확인하고,
OOM·처리량·과적합을 점검한 다음 5-fold로 비교한다. 2·5·6은 해당 비교축의 ablation이다.
프로토콜을 바꿀 때 config를 복사하고 새 run을 만든다. 최종 후보는 seed 42 외 43, 44로
학습 변동을 확인할 수 있다. `split.seed=42`는 유지하고 최상위 학습 `seed`만 바꾸면
동일한 분할에서 모델 초기화/dropout/negative sampling의 변동을 비교할 수 있다.

OOF 결과를 보고 여섯 조건 중 고르면 OOF에도 선택 편향이 남는다. upstream BM25/Top-2
선택에 이미 전체 개발 라벨이 쓰였으므로 새 독립 holdout이라고 부르지 않는다.
실험마다 모든 fold의 R@10, MRR@10, NDCG@10, 새 적중/새 실패, paired bootstrap 구간,
후보 포함률, 조건부 R@10을 기록한다. 최종 외부 지표는 사용자가 제출한 Kaggle R@10이다.

## 후보와 feature

`configs/ltr_candidates.json`의 기본 후보는 **dense top-1000 ∪ BM25 top-1000**이다.
기존 BM25 top-100 결과를 임의로 확장하지 않고, 기존 최선 BM25 config로 점수를 다시 계산한다.
전체 50,000개 상품을 검색하며, 정답을 보고 후보를 추가하지 않는다. 후보는 catalog index
순으로 저장하여 점수 동률을 catalog 순서로 결정한다.

19개 feature: 정렬한 리뷰별 cosine 5개, 평균/표준편차, Top-2/Top-3 평균,
1–2 및 1–5 점수 차이, 실제 BM25/raw·log1p·query-max 정규화 점수,
두 검색기의 reciprocal rank와 포함 여부, RRF다. BM25 목록 밖의 dense 후보도 **실제 BM25**
점수를 가진다. 목록 밖 reciprocal rank/RRF 기여가 0인 것은 truncated-list 정의다.
Query/item ID, gold position, category 라벨은 feature가 아니다.

필요한 배열은 query-major `[전체 후보 쌍,F=19]`, `offsets[N+1]`, `candidates[전체 후보 쌍]`,
`reviews[N,5,768]`, `products[50000,768]`다. 후보/feature 캐시는 1회 계산해 모든 모델이 공유한다.
원문 리뷰는 캐시에 복사하거나 로그로 출력하지 않는다. 원본 7개와 사용한 encoder 산출물의
SHA-256, ID 순서, shape, dtype, 단위 norm을 확인한다. AWS에서도 manifest의
원본 7개(data/raw 4개와 reference 3개)가 모두 필요하다.

1000+1000은 coverage를 우선한 시작점이며 최적값이라는 뜻은 아니다. 모델을 정한 뒤
500+500 등 후보 깊이만 바꾸는 별도 config/run에서 coverage, R@10, 시간, 저장공간을 비교한다.
후보 깊이를 바꾸면 feature와 학습 모델을 함께 다시 만들어야 한다.
기존 1000+100 후보 진단값을 1000+1000의 측정값으로 인용하지 않는다.

## 검증과 loss

Seed 42, gold product 단위 5-fold다. 각 outer fold는 4,000개 평가, 나머지 중
14,400개 학습·1,600개 inner validation을 사용한다(현재 전체 20,000개 기준).
**Tree 수/epoch 선택에는 inner validation R@10만 사용**한다. 후보 누락 query는
학습에서 제외하고 개수를 기록하며, validation/outer 평가에서는 실패로 유지한다.
MLP 표준화 mean/std는 해당 train pairs에서만 구하고 checkpoint buffer로 저장한다.

MLP는 `20 × dense_top2 + residual_MLP(features)`로 시작한다. 마지막 linear를 0으로
초기화하여 최초 순위가 dense와 같고, head가 residual을 학습한다. 이 20은 고정된
점수 scale 하이퍼파라미터로 config의 `residual_scale`에 있으며 임의의 안정화 보정이 아니다.
Feature scaling, dropout 0.1, AdamW weight decay 1e-4, warmup 10%+cosine,
inner R@10 early stopping을 기본값으로 둔다. Gradient clipping은 추가하지 않는다.

Interaction head는 `Wq`, `Wp`를 float32 norm으로 명시적으로 단위화하고
`cos(Wq_i,Wp)`를 계산한다. 이는 고정 E5 벡터를 대신 저장하는 변경이 아니라 학습 head 안의
angular metric이다. 0 norm은 epsilon으로 감추지 않고 오류로 중단한다. 5개 점수를 정렬하여
리뷰 순서에 불변이다. 한 minibatch에 반복되는 상품은 projection을 한 번 계산한다.
Backbone은 로드되지 않고, gradient는 projection과 MLP까지만 전달된다.

기본 listwise loss는 query마다 정답 하나에 대한 softmax cross entropy다.
`L=-log(exp(s_pos/T)/sum_j exp(s_j/T))`, 기본 T=1이다. 전체 후보를 사용한다.
`mlp_lambda`는 정답/오답의 logistic pair loss에 현재 순위의 `|ΔNDCG@10|`를 곱하고,
query별 weight 합으로 나눈 뒤 query 평균을 낸다. 이 정규화된 pairwise loss는 LightGBM의
tree lambda/hessian 구현과 동일한 알고리즘이 아니다. 순위/weight는 detach하고 pair score에는
gradient가 흐른다. 동률의 순서는 catalog 순서다.

`mlp_hardmix`는 현재 union 안 정답+127개 오답을 사용한다. 약 절반은 고정 RRF 상위 오답,
나머지는 잔여 후보의 무복원 무작위 표본으로 epoch마다 갱신한다. 현재 head로 온라인 mining을
하는 구현은 아니다. 이 sampled softmax는 full-pool loss와 다른 목적함수이며 importance
correction을 하지 않는다. Validation·OOF·test는 항상 전체 후보로 계산한다.

## AWS GPU 사용과 시간

이전 기록의 AWS 커널은 Python 3.10.20, PyTorch 2.10.0+cu128, NVIDIA L4였다.
현재 GPU/VRAM/드라이버는 노트북 첫 셀에서 다시 확인한다. **커널의 CUDA PyTorch를 유지**하고
`environment/requirements-mlp.txt`만 해당 `sys.executable`로 설치한다. Transformers 재설치나
encoder 다운로드는 필요 없다. AWS MLP에는 LightGBM이 필요 없다.
로컬 LambdaMART는 `environment/requirements-lambdamart.txt`를 사용하고 CPU 4 threads로 실행한다.

GPU MLP의 effective batch는 **128 queries**다. 기본 microbatch 후보 8/16/32/64/128에서
실제 데이터 gather, forward, loss, backward, AdamW를 warmup 후 3회 측정한다.
가장 긴 후보 그룹을 사용하고 peak memory가 전체 GPU의 85% 안에 있는 조건 중
queries/s가 가장 높은 크기를 선택한다. 프로파일링의 모델/optimizer 변경은 버리고 RNG도 복원한다.
이 값은 GPU 검증 전의 탐색 설정이지, L4의 최적 batch를 이미 측정했다는 뜻이 아니다.

Microbatch가 작으면 gradient accumulation으로 **128-query당 optimizer update**를 유지한다.
마지막 불완전 batch도 실제 query 수로 가중 평균한다. Dropout kernel과 부동소수점 합산 순서 때문에
microbatch가 달라지면 bitwise 동일한 학습은 보장하지 않는다. 실제 microbatch와 precision을 기록한다.

AMP는 CUDA에서 BF16 지원 시 BF16, 아니면 FP16+GradScaler다. Loss/reduction은 float32다.
CPU smoke는 float32이고, 검색 후보 생성은 AMP/TF32 없이 float32를 사용한다.
GPU와 CPU BLAS의 작은 수치 차이가 아주 가까운 순위를 바꿀 수 있으므로 동일 cache를 공유해 비교한다.

전체 feature/embedding이 가용 VRAM의 55% 이하이면 GPU에 한 번 적재하고, 아니면
CPU memory map + pinned minibatch 전송을 사용한다. 별도 DataLoader worker는 쓰지 않는다.
CPU 후보 index·sampling은 남아 있으며, GPU 사용률 자체보다는 기록된 처리량과 epoch 시간을 본다.
후보 생성의 BM25/정렬은 CPU 작업이므로 해당 단계에서 GPU 사용률이 낮을 수 있다.
`training.json`, `history.json`에 선택 batch·probe·epoch 처리량·peak memory가 남는다.
OOM이면 해당 run을 보존하고 config의 `residency="cpu"` 또는 batch 탐색 상한을 낮춘 새 run을 쓴다.

각 캐시의 최대 크기는 20,000×2,000×19×4 bytes의 feature 약 3.04 GB,
candidate ID 약 0.16 GB, 임베딩 약 0.46 GB다. 실제 합집합은 더 작다.
Train/test 캐시와 여유 공간으로 **약 10 GB 이상의 빈 디스크**를 준비하고, LambdaMART는
train pair 배열과 histogram을 추가로 사용하는 만큼 host RAM도 확인한다. 정밀 메모리/시간은 AWS 미측정이다.

## GitHub pull 후 AWS 실행

사용자가 GitHub에 코드를 올린 다음 AWS 프로젝트 root에서 `git pull`한다.
코드 변경만 Git으로 동기화하며, 원본 데이터·기존 encoder run·후보 캐시·checkpoint는
`.gitignore`에 의해 제외된다. 기존 AWS 데이터와 encoder run은 보존한다.

로컬 CPU 기준선과 **동일 후보로 엄밀하게 비교하려면** 로컬에서 만든
`runs/ltr_train_processed/` 폴더를 AWS의 `runs/` 아래로 한 번 복사한다.
캐시에는 원문 리뷰가 없고 고정 임베딩·candidate IDs·숫자 feature만 있다.
이 파일들은 GitHub에 올리지 않는다. 캐시 없이 AWS에서 `prepare`를 새로 실행할 수도 있지만,
CPU/GPU 수치 차이로 후보 경계가 달라지면 비교 도구가 이를 탐지하고 같은 cache 재사용을 요구한다.

AWS 기본 config `configs/ltr_mlp_aws.json`에는 MLP 네 조건만 있다.
`mlp.py`는 cv/refit/predict에서 LambdaMART를 지정하면 실행 전에 오류로 중단한다.
Notebook 기본 VARIANTS도 MLP 네 조건만 포함한다. 공통 `scripts/ltr.py`와 혼합 config는
과거 호출 호환용으로 유지하며, 새 AWS 실행에는 사용하지 않는다.

```bash
# AWS: 기존 CUDA torch 유지. 현재 kernel의 Python으로 실행한다.
python -m pip install -r environment/requirements-mlp.txt

# 로컬 cache를 복사하지 않았을 때만 새로 생성
python scripts/mlp.py prepare --full --run-id ltr_train_processed

# --cache에는 실제 cache 경로를 사용한다.
python scripts/mlp.py cv --cache runs/ltr_train_processed --folds 0 --run-id mlp_pilot
python scripts/mlp.py cv --cache runs/ltr_train_processed --run-id mlp_full

# 같은 config/variants/folds로 재개
python scripts/mlp.py cv --cache runs/ltr_train_processed --resume runs/mlp_full

# 전체 OOF를 확인한 뒤 선택. 예시는 최종 승자 선택이 아니다.
python scripts/mlp.py refit --cache runs/ltr_train_processed --cv-run runs/mlp_full --variant mlp_interaction --run-id mlp_refit
python scripts/mlp.py prepare --dataset test_queries --full --run-id ltr_test_processed
python scripts/mlp.py predict --cache runs/ltr_test_processed --model-run runs/mlp_refit --run-id mlp_predictions

# Git으로 함께 동기화한 로컬 OOF reference와 비교
python scripts/compare_ltr.py compare --cv-run runs/mlp_full --reference reports/lambdamart_processed_reference.json --output runs/mlp_vs_local_lambda.json
```

`prepare`는 기본적으로 `configs/ltr_candidates.json`을 사용한다. 위 두 train cache 경로는
서로 다른 예시이므로 실제 만든 경로로 통일한다. `--variants`를 생략하면 MLP 4조건 × 5-fold다.
Smoke를 먼저 실행할 때는 notebook의 `FULL=False`를 사용한다.
`run_mlp.sh`도 같은 MLP 전용 CLI를 호출한다.

로컬 LambdaMART 절차와 결과는 [로컬 CPU 안내](LambdaMART_로컬_CPU_실행.md)를 따른다.
OOF reference는 같은 전처리 후보로 다시 수행한 로컬 CV에서 export한다. 과거 raw reference는 쓰지 않는다.
JSON과 NPZ 숫자 순위 파일이며 원문 리뷰를 포함하지 않는다.
비교는 동일 query·gold·catalog·후보 배열·split을 검증한 뒤 paired R@10 차이를 계산한다.

Refit은 inner validation에서 선택한 fold별 best tree/epoch 수의 중앙값만큼 새로 학습한다.
Test label이나 test 점수로 epoch를 고르지 않는다. MLP warmup/cosine은 refit budget으로 다시
구성되므로 fold checkpoint를 이어 학습한 결과와 다르다. 전체 train/test cache일 때만
`ltr_submission.csv`로 출력하며, 제한 데이터는 `test_top10_preview.csv`로 구분한다.
CSV 11개 열, query 순서, 상품 존재/중복을 검증한다. Kaggle 업로드는 사용자가 수행한다.

MLP `last.pt`는 model/optimizer/scheduler/scaler/RNG, epoch, normalizer, best epoch를 저장한다.
Epoch 중간에 중단하면 마지막 완료 epoch부터 다시 실행한다. 같은 config·cache·code로 재개한다.
완료한 fold는 hash 확인 후 건너뛰며 LambdaMART의 미완료 fold는 처음부터 학습한다.
Refit 재개는 같은 인자에 `--resume runs/<refit-run>`을 추가한다.
`best.pt` inference는 저장된 normalizer와 eval mode를 사용한다.
`run_final.sh`는 최종 방법 확정 전의 기존 placeholder로 유지한다.

## 구현 근거

- [LightGBM 4.6.0 train API](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.train.html):
  group별 학습과 custom evaluation, 기본 metric을 끄고 Recall@10으로 early stopping.
- [LightGBM 4.6.0 parameters](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html):
  lambdarank, label_gain, truncation, deterministic CPU 설정.
- [PyTorch 2.6 AMP](https://docs.pytorch.org/docs/2.6/amp.html): autocast와 GradScaler.

구현 검증과 실제 AWS GPU/전체 학습 성능 검증을 구분한다.
