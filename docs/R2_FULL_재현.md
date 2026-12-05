# R2_FULL Top-500 제출 재현

R2_FULL epoch 1의 Stage 2 RRF Top-500 점수에 리뷰 시간·텍스트와 RRF 순위를 결합한 뒤 column normalization을 적용한다. strength 3, `T_F=1.3741944196909293`에서 사용자 보고 Kaggle Recall@10은 **0.85768**이다. 이 설정은 공개 리더보드에서 선택했다. 비교 실험과 기준 CSV는 [Kaggle 결과 기록](../reports/dnew_r2full_kaggle_20261204.json)에 있다.

## 환경

저장 점수 재현은 Python 3.12, PyTorch 2.6.0 CPU와 아래 의존성으로 검증했다. GPU 재채점은 사용 중인 CUDA 커널에 맞는 PyTorch를 사용한다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r environment/requirements-final.txt
```

## 입력 배치

경로는 저장소 루트 기준이다. 수업에서 받은 원본은 [원본 매니페스트](../data/source_manifest.json)의 경로에 둔다. Git에서 제외된 실행 자산은 표의 경로에 별도로 배치한다. [수업 데이터 안내](../README.md#데이터와-실행-환경)

| 경로 | 필요한 파일 |
|---|---|
| `data/raw/`, `reference/` | 원본 매니페스트의 7개 파일 |
| `data/processed/contriever/` | `catalog.json`, `train_gold.json`, `test_queries.json`, `manifest.json` |
| `runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz` | Stage 1 아카이브. SHA-256은 `configs/contriever_submission.json`에 기록 |
| `runs/dnew_stage2_rrf_test_candidates/` | `test_candidates.npz`, `summary.json` |
| `runs/dnew_stage2_rrf_test_top500_20261203/` | `test_candidates.npz`, `summary.json`, `expansion.json`, `tail/test_candidates.npz`, `tail/summary.json` |
| `runs/dnew_e3_continuation_matched_R2_FULL/` | 학습 `execution.json`, `summary.json` |
| `runs/r2full_k10_fusion_calibration_20261203/` | R2 dev에서 적합한 `r2full_dev.json` |
| `runs/dnew_e3_r2full_stage2_test/`, `runs/dnew_e3_r2full_stage2_test_201_500/` | `replay`에 필요한 각 구간의 `scores.npz`, `execution.json`, `summary.json` |

## 저장 점수로 CSV 재생성

```bash
bash scripts/run_final.sh replay --run-id final_replay
```

Windows PowerShell에서는 같은 진입점의 Python 명령을 사용할 수 있다.

```powershell
& .\.venv\Scripts\python.exe scripts/final_submission.py replay --run-id final_replay
```

결과는 `runs/final_replay/submission.csv`와 `summary.json`에 저장한다. 스크립트는 후보와 점수 파일, 쿼리·상품 순서, 학습 영수증과 calibration 해시를 검사한다. **19,858개 질의에 중복 없는 상품 ID 10개씩**을 쓰고, CSV SHA-256이 아래 값과 일치할 때 성공한다.

```text
fa1385f4b17493316381c48b5cabafdd11e3bc2ac291c47f6966a5524a513209
```

## 체크포인트로 재채점

`dist/r2_full_checkpoint.tar.gz`에서 `epoch_01.pt`를 학습 영수증과 같은 디렉터리에 배치한다. 아카이브 SHA-256은 `5813c7abda49b27e8b4427ea53edf01e9b5e9d39dec1b4a062be7b773590aa0f`다. `rescore`는 원본 ModernBERT 모델과 토크나이저를 로컬 캐시에서 읽는다. 인터넷이 가능한 환경에서 아래 명령으로 지정 리비전을 받는다.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("tomaarsen/reranker-msmarco-ModernBERT-base-lambdaloss", revision="4590c949adf44d33abcc5e899f7771e1099db27c", cache_dir="cache/huggingface/hub", allow_patterns=["*.json", "model.safetensors"])'
bash scripts/run_final.sh rescore --run-id final_rescore --score-gpus 0 1
```

GPU 번호는 현재 프로세스에 보이는 CUDA 인덱스다. 동일한 명령을 다시 실행하면 미완료 채점에서 이어서 진행한다. 고정 후보의 1–200위와 201–500위를 FP32로 채점한 뒤 기존 fusion과 column normalization을 적용한다. 새 CSV의 기준 해시 일치 여부는 `summary.json`의 `matches_reference`에 기록한다. `replay`는 보관한 원본 점수에서 CSV를 재생성하고, `rescore`는 새 모델 점수를 사용하므로 실행 환경에 따라 CSV 해시가 달라질 수 있다.

Top-500 후보를 다시 만들려면 `rescore`에 `--test-source-run runs/contriever_hybrid_kaggle_test_source_20261203`을 추가한다. 이때 기존 Top-200 스냅샷, 해당 hybrid run의 실행 영수증과 dense 순위 파일 3개, `runs/contriever_hybrid_kaggle_assets_20261117/`의 `lambda_fit.json`, Stage 2 체크포인트, BM25 캐시(`bm25_test.npz`, `bm25_test.json`)가 필요하다. 재생성된 Top-500의 후보 순서를 기준 스냅샷과 검증한 뒤 채점한다. 학습 단계의 설정과 명령은 [최종 ablation 실행 안내](최종_ablation_AWS_실행.md)에 있다.
