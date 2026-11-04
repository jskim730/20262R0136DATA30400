# E5-large AWS 인코딩 노트북 작성·로컬 검증

2026-11-05. 전처리 데이터를 frozen E5-large-v2에 통과시킨 개별 리뷰 벡터를 새 baseline으로
사용한다는 사용자 결정에 맞춰 `notebooks/03_e5_large_embeddings.ipynb`을 작성했다.
실제 AWS E5-large 인코딩/처리량/VRAM/검색 성능은 이번 로컬 작업에서 측정하지 않았다.

- 모델: `intfloat/e5-large-v2`, revision `f169b11e22de13617baa190a028a32f3493550b6`.
- 공유 구현: `encoding.py`의 선택적 attention 설정, `encoder_gpu.py`의 CPU pretokenization,
  길이별 batch 측정/순서 복원, memory-map 저장 및 산출물 검증.
- 진입점: 기존 `scripts/encode.py`에 선택적 `--gpu-config`를 추가했다.
  옵션을 생략하면 기존 fixed-batch Base/BGE 경로다.
- 새 notebook은 환경 준비 → 실제 32행 CUDA smoke → 전체 실행 → 재검증을 포함한다.
  L4에서는 native BF16 자동 선택, pooling/정규화/출력은 FP32다. FP32 비교도 config로 가능하다.
- catalog `[50000,1024]`, train 리뷰 `[20000,5,1024]`, test 리뷰 `[19858,5,1024]`를 저장한다.
  보조 평균 `queries.npy`는 호환성용이며 max/top2/top3/mean의 최종 선택은 보류한다.
- 기본 dense/LTR artifact 경로를 `runs/encoder_e5_large_processed`로 전환했다.
  새 후보 생성·학습·검색 집계 실험은 실행하지 않았다.
- 기존 Base/BGE 노트북·config와 과거 벡터/결과는 보존했다. 원본 데이터는 변경하지 않았다.

## 로컬 검증

- Python 3.12, PyTorch 2.6.0+cpu, Transformers 4.57.1. 실제 CUDA 검증과 구분한다.
- 전체 unittest **88개 통과**(15.097초). 인코더 관련 12개 포함.
- tiny BERT 실제 forward/backward, truncation의 final SEP 보존, 기존 pooling과 통계 일치,
  길이순 처리 후 전체 리뷰 위치 복원, CUDA OOM 분기/precision 선택 모의 검증,
  파일/shape/norm/보조 평균 검증과 산출물 변경 감지.
- 활성 Python 56개 파일의 Python 3.10 구문 검사, notebook 8개 코드 셀 구문 검사.
  새 notebook은 16개 셀이며 실행 출력 없이 저장했다. nbformat 패키지는 로컬에 없어서
  전용 schema validator 대신 JSON 구조와 코드 syntax를 확인했다.
- 원본 7개 manifest 검증. 전처리 50,000/20,000/19,858행은 loader를 통한
  고정 해시·schema·ID/정답/metadata/리뷰 순서 보존 검증을 통과했다.
- CLI `--help` 및 GPU config 연결 확인.
- 코드 ZIP 118개 파일 SHA-256/CRC, 새 모듈·config·노트북 포함과 notebook 출력 제거 확인.

패키지: `dist/review_matching_code_20261104T160537Z_6c685918.zip` (241,967 bytes).
UTC 파일명이며 한국 날짜는 2026-11-05다.
SHA-256: `2096520a54a62a93bc269c124b2d3a2b3e2da57fedb28e0cba58542432cc8e5a`.
코드 ZIP에는 원본/전처리 데이터, 모델, 벡터, 인증정보를 포함하지 않는다.

AWS에서 코드를 동기화하고 원본/확정 전처리 데이터를 배치한 뒤 CUDA kernel에서 새 notebook을
Run All 한다. 완료한 `encoder_artifacts.json` 검증 전에는 새 baseline 벡터가 생성됐다고 간주하지 않는다.
