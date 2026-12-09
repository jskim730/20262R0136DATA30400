# 최종 제출 재현 (R2_FULL Top-500)

최종 제출은 R2_FULL epoch 1의 Stage 2 RRF Top-500 점수에 리뷰 시간·텍스트 증거와 RRF 순위를 결합(fusion)한 뒤 column normalization(strength 3, `T_F=1.3741944196909293`)을 적용한 CSV다. 사용자 보고 Kaggle Recall@10은 **0.85768**이며, strength 3은 공개 리더보드에서 고른 값이다(사전 등록한 strength 2는 0.85386). 제출 기록과 비교 실험은 [Kaggle 결과 기록](../reports/dnew_r2full_kaggle_20261204.json)에 있다.

재현 수준은 세 가지다.

| 수준 | 장치 | 입력 | 결과 |
|---|---|---|---|
| 1. replay | CPU, 수 분 | 보관 점수·후보·학습 영수증 | 기준 CSV와 SHA-256 일치를 검사 |
| 2. rescore | GPU | R2_FULL 체크포인트 | 같은 코드로 다시 채점, 해시 일치 여부를 `summary.json`에 기록 |
| 3. 전체 학습 | GPU | 원본 데이터만 | `scripts/run_all.sh`의 순서로 모든 단계를 다시 실행 |

## 환경

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu   # GPU는 CUDA 빌드
python -m pip install -r environment/requirements.txt
```

`data/processed/`를 바이트 단위로 다시 만들 때는 Python 3.12(Unicode 15.0.0)와 `environment/requirements-preprocessing.txt`를 사용한다.

## 1. 저장 점수로 CSV 재생성 (replay)

필요한 파일은 GitHub Release `reproduction-v1`의 묶음으로 받는다. 각 묶음은 `configs/release_assets.json`의 SHA-256으로 검증한 뒤 저장소 루트에 풀린다.

```bash
python scripts/00_release.py download replay
```

풀린 뒤의 배치는 다음과 같다.

| 경로 | 필요한 파일 |
|---|---|
| `data/raw/` | 원본 매니페스트의 데이터 4개(`reference/` 3개는 있을 때만 검사) |
| `data/processed/` | `catalog.json`, `train_gold.json`, `test_queries.json`, `manifest.json` |
| `runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz` | Stage 1 아카이브(SHA-256은 `configs/contriever_submission.json`) |
| `runs/dnew_stage2_rrf_test_candidates/` | `test_candidates.npz`, `summary.json` |
| `runs/dnew_stage2_rrf_test_top500_20261203/` | `test_candidates.npz`, `summary.json`, `expansion.json`, `tail/test_candidates.npz`, `tail/summary.json` |
| `runs/dnew_e3_continuation_matched_R2_FULL/` | 학습 `execution.json`, `summary.json` |
| `runs/r2full_k10_fusion_calibration_20261203/` | R2 dev에서 적합한 `r2full_dev.json` |
| `runs/dnew_e3_r2full_stage2_test/`, `runs/dnew_e3_r2full_stage2_test_201_500/` | 각 구간의 `scores.npz`, `execution.json`, `summary.json` |

```bash
bash scripts/run_final.sh replay --run-id final_replay
```

결과는 `runs/final_replay/submission.csv`와 `summary.json`이다. 후보·점수 파일, 쿼리·상품 순서, 학습 영수증, calibration 해시를 검사하고 **19,858개 질의에 중복 없는 상품 ID 10개씩**을 쓴다. CSV SHA-256이 아래 값과 같아야 성공한다.

```text
fa1385f4b17493316381c48b5cabafdd11e3bc2ac291c47f6966a5524a513209
```

calibration을 다시 계산해 쓰려면 `scripts/11_calibration.py`로 새 run을 만든 뒤 `--calibration-run runs/<새 run>`을 추가한다. 다시 계산한 가중치는 부동소수점 합산 순서 때문에 보관본과 1e-14 수준에서만 다르며, 이 차이는 상대 오차 1e-9 이내인지 검사한다. 로컬 검증에서 같은 CSV 해시가 나왔다.

## 2. 체크포인트로 재채점 (rescore)

`rescore` 묶음은 replay 입력에 R2_FULL 체크포인트(`runs/dnew_e3_continuation_matched_R2_FULL/epoch_01.pt`)와 Top-500 재생성용 test 순위·LambdaMART 자산을 더하고, 원본 ModernBERT 모델과 토크나이저를 고정 revision(`4590c949…`)으로 `cache/huggingface/hub`에 받는다.

```bash
python scripts/00_release.py download rescore
bash scripts/run_final.sh rescore --run-id final_rescore --score-gpus 0 1
```

GPU 번호는 현재 프로세스에 보이는 CUDA 인덱스다. 같은 명령을 다시 실행하면 미완료 채점에서 이어간다. 1–200위와 201–500위를 FP32로 채점한 뒤 같은 fusion과 column normalization을 적용한다. 새 점수를 쓰므로 하드웨어에 따라 CSV 해시가 달라질 수 있으며, 일치 여부는 `summary.json`의 `matches_reference`에 기록한다.

Top-500 후보까지 다시 만들려면 `--test-source-run runs/contriever_hybrid_kaggle_test_source_20261203`을 추가한다. 필요한 dense 순위 파일, LambdaMART·Stage 2 가중치, BM25 캐시는 `rescore` 묶음에 들어 있다.

## 3. 전체 학습

[`scripts/run_all.sh`](../scripts/run_all.sh)가 원본 데이터에서 제출 CSV까지 모든 단계를 의존 순서대로 실행한다. run ID는 `configs/`에 고정된 이름과 같다. 단계별 스크립트와 구현 모듈은 다음과 같다.

| 단계 | 스크립트 | 모듈 | 장치 | 산출물 |
|---|---|---|---|---|
| 0 전처리 | `01_preprocess.py` | `data.pipeline` | CPU | `data/processed/`, `data/processed/contriever/` |
| 1a BM25 | `02_bm25.py` | `retrieval.bm25_run` | CPU | `bm25_v3_fixed_20261104_full` |
| 1b Contriever Stage 1 | `03_stage1_contriever.py` | `retrieval.stage1_training` | GPU | `contriever_maxsim_chunk8_eval16` (epoch 5·8 사용) |
| 1c Contriever Stage 2 | `04_stage2_contriever.py` | `retrieval.stage2_training` | GPU | `contriever_stage2_round1` (`weights_epoch_04_q18000.pt` 사용) |
| 1d hybrid dev 순위 | `05_hybrid_validation.py evaluate` | `retrieval.hybrid` | CPU | `contriever_hybrid_validation_20261117` |
| 1e test 순위 | `06_hybrid_test.py fit`, `generate` | `retrieval.hybrid_kaggle` | CPU / GPU | 자산 폴더, `contriever_hybrid_kaggle_test_source_20261203` |
| 2a 후보 스냅샷 | `09_dnew.py prepare-*` | `reranker.expansion`, `retrieval.stage2_rrf` | CPU | dev Top-200(Stage 1 RRF), 5리뷰 dev, test Top-200(Stage 2 RRF) |
| 2b ModernBERT B0 | `07_modernbert_b0.py` | `reranker.modernbert` | GPU | mining, epoch-2 학습, 겹침 probe 점수 |
| 2c 겹침 분할 | `08_overlap_split.py` | `reranker.overlap_split` | CPU | `modernbert_overlap_fusion_epoch2_k200` |
| 2d D_new | `09_dnew.py train`, `score` | `reranker.expansion*` | GPU | `docexp_d_new`, 학습·5리뷰 점수 |
| 2e R2 / R2_FULL | `10_continuation.py` | `reranker.continuation*` | GPU | `dnew_e3_continuation_matched_R2`, `_R2_FULL` |
| 3a calibration | `11_calibration.py` | `postprocess.calibration` | CPU | `r2full_k10_fusion_calibration_20261203` |
| 3b test Top-500 | `09_dnew.py score --kind test`, `12_test_top500.py` | `reranker.test_expansion` | CPU / GPU | 1–200위, 201–500위 점수 |
| 3c 제출 | `13_final_submission.py` | `postprocess.final_submission` | CPU | `submission.csv` |

GPU 학습은 장치와 라이브러리에 따라 비트 단위로 같지 않다. 새로 학습한 산출물로 이어 가려면 아래 설정의 고정 해시를 새 산출물의 값으로 바꾼다. 해시 검사는 서로 다른 산출물이 섞이는 것을 막기 위한 것이다.

| 설정 | 키 | 대상 |
|---|---|---|
| `configs/contriever_submission.json` | `stage1_archive_sha256` | Stage 1 아카이브 |
| `configs/contriever_hybrid.json` | `evaluation.stage2_archive_sha256` | Stage 2 아카이브 |
| `configs/contriever_maxsim_stage2.json` | `init_member_sha256` | Stage 2 초기화에 쓰는 Stage 1 체크포인트 |
| `configs/contriever_stage2_rrf.json` | `stage2_sha256` | Stage 2 RRF에 쓰는 체크포인트 |
| `configs/dnew_continuation*.json` | `parent_sha256`, `test_score_sha256`, `full_data.*_sha256` | D_new 체크포인트와 점수 |
| `configs/final_submission.json`, `reports/dnew_r2full_kaggle_20261204.json` | `calibration_sha256`, 체크포인트·점수·CSV 해시 | 최종 제출 기록 |

전체 학습은 이 정리 이후 다시 실행하지 않았다. 리팩터링 후 로컬(Windows, Python 3.12, PyTorch 2.6.0 CPU)에서 확인한 범위는 [README](../README.md#검증-현황)에 있다.
