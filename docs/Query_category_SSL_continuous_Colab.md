# RoBERTa query classifier의 연속 SSL

`notebooks/13_query_category_roberta_continuous_ssl_colab.ipynb`는 기존
`query_roberta_base_ssl_v1`의 선택된 best에서 시작한다. Supervised 5 epoch를 다시 학습하지 않는다.
기존 18,000/2,000 split, 리뷰 다섯 개, conditional path NLL, confidence 0.95,
4-review student, pseudo NLL와 soft KL 및 전체 unlabeled batch 분모를 유지한다.

## Drive에서 준비할 파일

1. 이미 사용한 `query_category_ssl_colab_upload.zip` (새로 만들거나 다시 올릴 필요 없음).
2. 새 `runs/query_category_ssl_continuous_patch.zip`을 MyDrive에 업로드.
3. 기존 학습 폴더 `MyDrive/query_category_ssl/query_roberta_base_ssl_v1/`를 보존.
   `run.json`, `summary.json`, `splits.json`, `taxonomy.json`과 summary가 가리키는
   실제 `ssl_02/best.pt`가 필요하다. 결과 ZIP에는 가중치가 없어 결과 ZIP만으로 시작할 수 없다.

노트북에서 `BUNDLE_ZIP`, `PATCH_ZIP`, `INITIAL_RUN_DIR`, `RUN_ID`를 확인한 뒤 위에서부터 실행한다.
새 WORK 폴더를 사용하고 이전 run에 쓰지 않는다. Patch는 별도 모듈/CLI/config를 추가하며
기존 round-based `query_category_ssl.py`와 `category_hierarchy.py`는 바꾸지 않는다.
Patch manifest는 요구 입력 bundle identity와 기존 두 모듈의 해시를 확인한다.
새 config의 backbone/tokenizer/길이/pooling/head/taxonomy/split이 초기 모델과 다르면 실행을 거부한다.

## 새 학습 동작

- **매 epoch 평가:** full-path Top-1과 NLL 등을 측정한다. Best 선택은 기존처럼 `(Top-1, -NLL)`이다.
- **Teacher 갱신:** 기본 2 epoch마다 현재 best로 무라벨 전체를 다시 예측한다.
  Best가 바뀌지 않았으면 기존 teacher cache를 재사용한다. `teacher_refresh_epochs=1`로 매 epoch 갱신할 수 있다.
- **Optimizer 유지:** teacher 갱신 시 student 가중치와 AdamW moments, scheduler, scaler, RNG를 보존한다.
  하나의 GPU 모델에 잠시 best teacher 가중치를 불러 예측하고 student 가중치를 복원한다.
  Teacher 확률은 CPU의 `[unlabeled,500]` cache이며 validation은 SSL 입력에 포함하지 않는다.
- **학습률:** 최초 backbone/head LR은 기존 SSL의 `5e-6 / 5e-5`다.
  Warmup+고정 2-epoch 선형 감소를 대신해 `ReduceLROnPlateau`를 매 validation Top-1에 적용한다.
  기본 `lr_patience=1`, `lr_factor=0.5`이므로 연속 2회 Top-1 미개선 후 절반으로 낮춘다.
  LR 하한은 최초 LR의 0.02배다. Teacher 갱신 때 LR을 다시 올리지 않는다.
- **Early stopping:** Top-1이 `min_delta=0.0`보다 크게 향상되지 않은 epoch가 연속 3개면 종료한다.
  Top-1 동률의 NLL 개선은 best checkpoint를 갱신할 수 있지만 early-stopping patience를 초기화하지 않는다.
  초기 checkpoint의 재평가 Top-1을 첫 기준으로 삼으므로 초기 best보다 계속 나쁘면 3 epoch 뒤 종료한다.
- **최대 epoch:** 추가 20 epoch는 상한이다. 보통 early stopping이 먼저 종료한다.
- **채택 0개:** pseudo-label이 없으면 정답 18k의 학습을 계속한다. 이후 best가 좋아지면 teacher를 다시 확인한다.
- **Ramp:** 기존 200 successful update ramp는 새 continuation 시작 시 한 번 적용하며 teacher 갱신 때 초기화하지 않는다.

설정은 `configs/query_category_ssl_continuous_roberta.json` 및 노트북 설정 셀에서 바꾼다.
공유 baseline config와의 호환을 위해 `training.epochs`, `ssl.rounds`, `ssl.epochs`,
`training.warmup_fraction`, `training.keep_completed_resume_checkpoint` 키가 남아 있지만
이 연속 경로의 종료/스케줄/체크포인트 보관을 제어하지 않는다.
여기서는 `continuous.*`가 종료와 스케줄을 제어하며 `last.pt`를 항상 보관한다.

## 초기화와 재개

기존 실험은 stage 완료 시 optimizer checkpoint를 삭제하도록 설정돼 있었다.
따라서 **이번 새 run을 시작할 때에는 best 모델 가중치만 가져오고 optimizer를 한 번 새로 만든다.**
그 후에는 모든 epoch와 teacher 갱신에 걸쳐 optimizer 상태를 유지한다.
이 차이와 LR 정책 변경은 원래 실험과 비교할 때 명시해야 한다.

중간에 Colab이 끊기면 같은 노트북/ZIP/config/RUN_ID에서 `RESUME=True`로 재실행한다.
`last.pt`는 마지막 student의 model/optimizer/scheduler/scaler/RNG/epoch 내부 위치와 teacher cache 위치를 저장한다.
완료된 run의 resume은 저장된 summary를 반환한다. 설정이나 상한을 바꿔 완료 run을 연장하는 기능은 아니다.
변경된 설정은 새 RUN_ID를 사용하며, 이 경우 초기 모델의 best에서 새 optimizer로 시작하는 새 실험이다.

Best는 immutable epoch 파일에 먼저 저장하고 `last.pt`의 포인터를 갱신한다.
중간 저장이 끊겨도 이전 `last.pt`가 참조하는 best는 남는다. Commit 이후 이전 epoch best는 정리하며,
initial checkpoint와 선택된 best, 마지막 전체 training state를 보관한다.
Drive의 atomic temporary checkpoint와 공개 모델 cache를 고려해 여유 공간을 확보한다.
노트북은 가용 공간을 표시한다. 이전 노트북의 25GB 여유 공간 기준을 보수적으로 유지한다.

## 출력과 해석

Smoke는 별도 폴더/작은 split에서 threshold를 낮춰 SSL backward를 확인한다. Full config에는 영향을 주지 않는다.
매 epoch Top-1/Top-3/NLL, supervised/pseudo/KL loss, LR, teacher acceptance가 기록된다.
최종 query 예측은 동일한 기존 export 함수를 사용하며 gold로 덮어쓰지 않는다.
결과 ZIP에는 JSON/NPZ만 넣으며 input 리뷰와 model/optimizer는 제외한다.
가중치와 `last.pt`는 Drive run 폴더에 남는다.

Validation은 epoch, LR, early stopping, teacher 선택에 쓰는 개발 데이터다.
Train 예측은 in-sample이고 test는 transductive이며 OOF나 독립 retrieval 성능이 아니다.
Classifier Top-1 향상이 상품 R@10 향상을 보장하지 않는다.
현재 문서의 학습 동작은 CPU tiny RoBERTa로 검증했으며 full T4 continuation의 속도/VRAM/성능은 아직 측정하지 않았다.

## 로컬 패키지 생성 / CLI

```powershell
.\.venv\Scripts\python.exe scripts/prepare_query_category_ssl_continuous_colab.py
```

노트북이 추출한 WORK 기준:

```bash
python scripts/query_category_ssl_continuous_colab.py verify --bundle . --initial-run /path/to/original_run
python scripts/query_category_ssl_continuous_colab.py train --bundle . --initial-run /path/to/original_run --output /path/to/new_run
python scripts/query_category_ssl_continuous_colab.py train --bundle . --output /path/to/new_run --resume
python scripts/query_category_ssl_continuous_colab.py label --bundle . --output /path/to/new_run
```

## TITAN Xp에서 epoch 20 이후 이어서 학습

기존 입력 ZIP과 `query_category_ssl_continuous_titan_xp_patch.zip`을 새 작업 폴더에 풀고
해당 폴더에서 아래 명령을 실행한다. 기존 입력 ZIP에 포함된 리뷰는 작업 머신에서만 읽는다.
Drive의 **전체** `query_roberta_base_ssl_continuous_mb4_extend_v1` 폴더를 복사한다.
`run.json`, `config.json`, `summary.json`, `last.pt`, `checkpoints/epoch_0017.pt`,
`pseudo/refresh_0009.npz`와 split/taxonomy 등의 run 메타데이터가 있어야 한다.

TITAN Xp는 Pascal (compute capability 6.1)이다.
[NVIDIA GPU 표](https://developer.nvidia.com/cuda/gpus/legacy)
설치 예시는 Linux/Windows용 PyTorch 2.8.0 CUDA 12.6 wheel을 사용한다.
이 릴리스의 CUDA 12.6 빌드는 Pascal을 지원한다.
[PyTorch 설치표](https://pytorch.org/get-started/previous-versions/#v280)
[PyTorch 아키텍처 공지](https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128)

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy transformers==4.57.1 sentencepiece==0.2.1 protobuf==6.33.0
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list()); x=torch.randn(32,32,device='cuda',requires_grad=True); (x @ x).square().mean().backward(); torch.cuda.synchronize()"
```

```bash
python scripts/query_category_ssl_continuous_colab.py extend --bundle . --initial-run "/path/to/query_roberta_base_ssl_continuous_mb4_extend_v1" --output runs/query_roberta_titan_xp_v1 --config configs/query_category_ssl_continuous_titan_xp.json
python scripts/query_category_ssl_continuous_colab.py train --bundle . --output runs/query_roberta_titan_xp_v1 --resume
python scripts/query_category_ssl_continuous_colab.py label --bundle . --output runs/query_roberta_titan_xp_v1
```

- FP32, train/eval microbatch 2, effective batch 32를 사용한다. Full update는 supervised microbatch 16개를 누적하고 SSL gradient를 더한다. 처음부터 VRAM이 부족하면 override의 microbatch를 1로 낮추고 새 출력 폴더에서 준비한다.
- Epoch 20 student와 AdamW moments, epoch 17 teacher의 pseudo cache, 기존 history를 가져온다. Confidence threshold는 0.95다. 새 런타임에서 epoch 17을 재평가하고 그 Top-1을 early stopping과 LR scheduler의 기준으로 삼는다. 새 scheduler, scaler와 seed에서 초기화한 CUDA RNG를 사용한다.
- 마지막 LR의 2배인 backbone/head `6.25e-7 / 6.25e-6`로 시작한다. Top-1이 4 epoch 연속 개선되지 않으면 LR을 절반으로 줄이며 하한은 시작 LR의 25%다. 8 epoch 연속 개선이 없으면 멈추고, 최대 epoch 40까지 실행한다. 상한 없이 patience로 종료하려면 override의 `max_epochs`를 `null`로 둔다.
- 재개는 같은 `train ... --resume` 명령을 사용한다. 첫 `extend`가 저장한 출력 폴더의 config를 읽는다. 완료 후 `summary.json`의 `transfer_validation`과 최종 `validation`을 비교하면 동일 런타임에서의 변화를 확인할 수 있다.
