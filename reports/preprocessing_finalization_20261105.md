# 전처리 데이터 확정 및 기본 입력 전환

2026-11-05. 승인한 최종 전처리 데이터를 `data/processed/`로 확정했다. 개발 단계의 v3와 세 JSON의 SHA-256이 동일하다. 새로운 텍스트 삭제/정규화 규칙은 추가하지 않았다.

## 변경

- 단일 진입점: `python scripts/preprocess.py`, 설정: `configs/preprocessing.json`. 원본에서 중간 데이터 없이 기본 cleaning → catalog 완전 중복/확실한 장식 제거 → tokenizer-aware 정규화를 수행한다.
- 정식 출력: `data/processed/catalog.json`, `train_gold.json`, `test_queries.json`. manifest/config/summary/코드 snapshot/텍스트 없는 audit를 함께 저장한다.
- 공유 `load_source`와 BM25, 인코딩, dense 검색, LTR 후보·학습·예측의 기본 입력을 전처리 데이터로 전환했다. 원본 검증용 `load_raw_source`는 별도로 유지한다.
- `configs/bm25.json`에 기존 k1=8, b=1, log query weighting, DF 비율 0.5 조건을 유지했다. 재튜닝하지 않았다.
- 새 encoder run이 검증 가능한 `encoder_artifacts.json`을 저장한다. 기본 dense/LTR 설정은 `runs/encoder_processed`를 사용하며 원본 벡터·옛 캐시는 거부한다.
- 노트북·AWS 준비·환경/진입점 문서를 현재 경로에 맞췄다. 학습 모델, seed, split, loss, metric, 최적화 설정은 변경하지 않았다.

## 데이터 검증

| 대상 | 행 수 | Raw 대비 변경 행 | Raw 문자 수 | 전처리 문자 수 |
|---|---:|---:|---:|---:|
| catalog | 50,000 | 10,635 | 65,853,724 | 65,291,941 |
| train_gold | 20,000 | 11,652 | 40,728,268 | 40,275,948 |
| test_queries | 19,858 | 11,893 | 42,390,910 | 41,905,877 |

원본 7개를 생성 전후 및 최종 정리 후 manifest로 검증했다. ID/정답/metadata/리뷰 순서를 유지했다. 저장 텍스트에 512-token truncation을 적용하지 않았다.

```text
catalog.json: 9b0d4f28286c4402c7728e95ce6368dd28bdbb823bb7ba6d5b48b6694848f62c
train_gold.json: 3a28fcd0ce92de31edac2c4f542e24cd9a4024b2c01e762ead5f8aae90ca8a03
test_queries.json: f84351cf432b1d7923a236a609c481d842cc34ea26504ebae0d6f180bd13e60f
```

## 정리와 보존

중간 데이터 디렉터리 5개와 개발용 코드/config/helper 등 총 27개 경로, 1,070,240,756 bytes(약 1.07 GB)를 삭제했다. 삭제 대상은 검증한 프로젝트 하위 경로에 한정했다.
확정 데이터를 재생성하고 기존 v3·통합 재현본 양쪽과 해시가 일치함을 먼저 확인했다.

- 이전 코드/config/test/notebook/docs 119개: `runs/preprocessing_transition_20261104/legacy_code.zip`.
- 이전 config/manifest/summary/검증 기록: 같은 폴더의 `dataset_metadata/`, `legacy_dataset_manifests.json`.
- 옛 일회성 helper: `legacy_helpers.zip`. 삭제 목록·바이트 수·검증 증거는 같은 폴더와 본 JSON 보고서에 저장했다.
- 원본 `data/raw/`, `reference/`, 기존 BM25/E5/LTR의 run·점수·checkpoint·벡터·제출 CSV는 보존했다. 과거 보고서의 이전 데이터 경로는 당시 위치이며 이제 보관한 재현 코드/manifest를 참조한다.

## 실행 검증

- 전처리/데이터 계약/BM25/인코더/LTR 67개, dense 및 진단 15개: 총 82개 테스트 통과. 합성 encoder forward/backward, head training/resume 등 기존 검증을 포함한다.
- 활성 Python 파일 compile, notebook code cell 24개 syntax 및 출력 제거 확인.
- 기본 명령으로 전체 catalog 50,000개와 query 32개 BM25 smoke 실행. 기존 승인 데이터 run의 같은 query와 상위 100개 index·float64 score·query 순서·설정이 정확히 일치했다. 이 32개 지표를 전체 성능으로 해석하지 않는다.
- 실제 과거 raw E5 입력과 raw LTR 캐시가 새 검색/학습 전에 거부되는지 확인했다.
- 전처리 명령 재실행이 정상 출력의 해시·provenance를 검증한 뒤 재사용하는지 확인했다.
- 코드 ZIP 생성·CRC·SHA-256 목록 113개 검증, 새 모듈/설정 포함 및 중간 버전 진입점·데이터/벡터 제외 확인. 패키지: `dist/review_matching_code_20261104T153330Z_01cf1ea0.zip`.

## 이후 실험의 조건

정확한 원본 재생성은 Python 3.12 / Unicode 15.0.0과 `environment/requirements-preprocessing.txt`를 사용한다. 고정 revision의 tokenizer 5개 파일이 없으면 `--download-tokenizer`로 준비하며 각 해시를 검증한다. 생성된 데이터의 로딩/학습은 기존 지원 Python 3.10+ 환경에서 가능하다.
추가 독립 재현은 `python scripts/preprocess.py --output-dir data/reproduction --report-stem reports/preprocessing_reproduction`으로 실행한다. 원본은 수정하지 않고 외부 LLM에 데이터를 보내지 않는다.

다음 dense/LTR 실행에는 전처리 데이터로 재인코딩 후 후보 캐시·학습 모델을 새 run에 만들어야 한다. 현재 코드의 기본 전체 인코딩 명령은 다음과 같다.

```bash
python scripts/encode.py --config configs/encoder_e5_base_v2.json --full --run-id encoder_processed
```

이번 작업에서 전체 재인코딩·학습·튜닝·전체 검색 재실험·Kaggle 제출은 수행하지 않았다. 확정 전처리 데이터의 기존 전체 개발 BM25 R@10은 0.39675이며, 초기 cleaning의 Kaggle 0.42088은 사용자 보고값이다. 확정 데이터의 새 Kaggle 점수로 옮겨 기록하지 않는다.
