# 전처리 데이터 + E5-large baseline

> 과거 E5 v2 임베딩 절차를 기록한 문서다. 전용 노트북을 정리했고 기존 전체 임베딩과 검증 결과를 보존한다.

2026-11-05. 새 baseline의 encoder는 `intfloat/e5-large-v2`다. 이번 단계는 frozen
encoder 추론이며, 집계 방식 선택이나 MLP 학습을 실행하지 않는다.

## AWS 실행

1. 변경한 코드를 사용자가 업로드/동기화한다. 기존 CUDA PyTorch >=2.6 kernel을 유지한다.
2. 원본 manifest의 7개 파일을 `data/raw/`, `reference/`에 둔다. 로컬에서 확정한
   `data/processed/` 폴더 전체를 manifest와 함께 복사한다. Python 3.10에서 다시 전처리하지 않는다.
3. `notebooks/03_e5_large_embeddings.ipynb`을 열고 Run All 한다. 환경 검사와 필요한
   Transformers/NumPy 설치가 포함되어 기존 02/03 노트북은 선행 실행하지 않아도 된다.
4. 32행 GPU smoke가 통과하면 전체 인코딩이 실행된다. 결과를
   `runs/encoder_e5_large_processed/`에 저장하고 해시·형상·순서·norm을 재검증한다.
   동일 run은 덮어쓰지 않는다. 재실행은 새 `FULL_RUN_ID`를 쓴다.

터미널에서도 같은 공통 코드를 실행한다.

```bash
python scripts/encode.py --config configs/encoder_e5_large_v2.json --gpu-config configs/encoder_gpu.json --limit 32
python scripts/encode.py --config configs/encoder_e5_large_v2.json --gpu-config configs/encoder_gpu.json --full --run-id encoder_e5_large_processed
```

기존 `02_encoder_setup.ipynb`, `03_encoder_experiment.ipynb`와 Base/BGE config는
재현·비교용으로 보존했다. GPU 옵션을 생략하면 기존 fixed-batch 경로를 사용한다.

## 벡터 의미와 데이터 흐름

- 상품 title/store/features/description → `passage: ` prefix → `[50000,1024]`.
- 각 query의 리뷰 5개 → query-major 순서로 flatten → 각각 `query: ` prefix →
  `[N*5,1024]` → 원래 순서를 복원해 `[N,5,1024]`로 저장한다.
- 모델 내부는 attention mask를 적용한 token mean pooling, FP32 누적과 L2 정규화를 사용한다.
- 512 tokens는 prefix/special token을 포함한다. 저장 원문을 바꾸지 않고 입력 시에만 truncation한다.
- 리뷰 벡터는 항상 보존한다. `queries.npy`는 기존 도구 호환성용 정규화 평균이며
  mean/max/top2/top3의 최종 선택을 뜻하지 않는다. 집계 실험은 후속 단계다.

## GPU 실행 설정

`configs/encoder_gpu.json`에서 precision, batch 후보, 길이 구간, 메모리 예산,
warmup/측정 횟수와 CPU tokenization chunk를 조정한다. 모델 조건은 별도 encoder config에 둔다.

- `auto`는 native BF16 지원 시 BF16, 그 외 FP32다. BF16은 GPU forward/weight 정밀도이고
  pooling·정규화·출력은 FP32다. FP32와 동일한 수치 결과라고 가정하지 않는다.
- SDPA를 명시하며 추가 FlashAttention 설치나 TF32 옵션 변경은 없다.
- CPU에서 미리 tokenize하고 길이 구간별 stable sort한다. 원래 index에 직접 써서
  상품/쿼리/리뷰 순서를 보존한다. 원본·전처리 파일은 수정하지 않는다.
- 64/128/256/512 tokens로 padding하여 batch 16/32/64/128/256을 warmup 후 측정한다.
  GPU 전송/forward/CPU 전송을 포함한 처리량이 가장 높고 메모리 예산을 충족하는 batch를 선택한다.
  실제 인코딩은 batch 내 최장 길이(8의 배수)까지만 padding한다.
- CUDA OOM인 후보는 제외한다. 실제 실행 중 OOM이면 아직 저장하지 않은 batch를 줄여 재시도하고
  해당 변경을 기록한다. 최소 batch도 실패하면 run을 실패 상태로 남긴다.
- 자동 선택은 탐색 범위 내 측정값이며 GPU 100% 사용이나 최적 처리량을 보장하지 않는다.
  CPU tokenization·파일 저장 구간에는 GPU 사용률이 낮을 수 있다.

FP32 비교는 GPU config를 복사해 `precision="float32"`로 설정하고 새 run ID를 사용한다.
모델 revision은 전체 commit `f169b11e22de13617baa190a028a32f3493550b6`로 고정하고
실제 사용한 commit도 summary에 기록한다.

## 산출물과 후속 연결

`config.json`은 해결된 정밀도, `requested_config.json`은 요청 조건,
`gpu_config.json`은 실행 설정, `batch_profile.json`은 길이별 측정/선택/실행 중 축소를 담는다.
`runtime.json`은 코드 해시·패키지 버전, `summary.json`은 모델 commit·입력 해시·shape·시간·padding/
truncation 통계·메모리 측정값을 담는다. probe가 CUDA peak counter를 재설정하므로 최종 peak는
기록된 probe와 dataset 측정값의 최대치이며 연속 외부 GPU telemetry가 아니다.
검증한 벡터·ID·설정의 SHA-256을 `encoder_artifacts.json`에 저장한다.

기본 dense/LTR config는 새 run을 참조한다. 기존 후보 cache와 checkpoint는 새 encoder에
재사용하지 않는다. 검색 집계와 후보 생성 규칙의 선택은 후속 비교에서 확정한다.
원문 리뷰를 로그나 외부 API로 보내는 동작은 없다.

이번 작성 환경은 CPU PyTorch다. 합성 BERT의 token/shape/순서/저장/역전파 검증과 CUDA 제어의
모의 검증을 실제 AWS E5-large 실행·성능 측정과 구분한다.

구현 근거: [E5-large 모델 카드](https://huggingface.co/intfloat/e5-large-v2),
[Transformers 4.57.1 attention 설정](https://huggingface.co/docs/transformers/v4.57.1/attention_interface).
