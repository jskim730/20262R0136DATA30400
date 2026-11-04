# Raw → v3 통합 전처리 검증

하나의 진입점에서 원본 검증 → v1 cleaning → catalog v2 중복/장식 처리 → v3 tokenizer-aware 정규화를 실행했다.
기존 규칙 함수를 재사용하며 v1/v2/v3 중간 데이터셋 파일을 읽지 않는다. 최종 데이터 3개는 기존 v3와 SHA-256이 같다.

- 출력: `data/processed/preprocessed_v3_reproduced_20261104`
- 원본과 기존 v1/v2/v3, 검색 결과는 보존했다. 토큰화만 사용했고 인코딩·검색·학습·외부 API는 실행하지 않았다.

| 대상 | 행 수 | Raw 대비 변경 행 | 최종 v3 해시 일치 |
|---|---:|---:|---|
| catalog | 50,000 | 10,635 | 확인 |
| train_gold | 20,000 | 11,652 | 확인 |
| test_queries | 19,858 | 11,893 | 확인 |

## 재현

```powershell
& .\.venv\Scripts\python.exe scripts/preprocess.py --config configs/preprocessing_v3.json
```

Raw 원본과 고정된 로컬 tokenizer 파일이 필요하다. 단일 config에 모든 단계의 규칙·tokenizer/원본/기대 출력 해시·dependency 버전이 들어 있다.
재실행 시 config를 복사해 output_dir/report_stem만 새 경로로 지정한다. 단계별 결과를 디스크에 만들 필요는 없다.
최종 데이터셋 JSON 3개의 바이트 일치를 검증한다. 실행 시각·통합 provenance·audit 구조가 다른 metadata 파일은 기존 v3와 같을 필요가 없다.

## BM25 후속 비교

- k는 후보 개수와 혼동될 수 있으므로 TF 포화 파라미터는 k1으로 표기한다. 현재 기준은 k1=8, b=1이다.
- 중복/단위/문자 정리로 TF·DF·문서 길이·평균 길이·query term 통계가 바뀐다. 따라서 기존 k1/b가 전처리 데이터에서도 최선인지 재검증해야 한다.
- 먼저 v3에서 기존 파라미터를 고정한 기준선을 평가하고, 동일 v3·동일 검증 query·전체 catalog에서 k1/b만 재탐색해 전처리 효과와 튜닝 효과를 분리한다.
- 기존 query weighting, 필드 구성, DF 필터 설정은 우선 고정한다. BM25F 등 방법 변경은 별도 실험이다.
- 개발 데이터는 기존 선택에 이미 사용됐으므로 새 독립 holdout 점수로 부르지 않는다. 고정된 검증/OOF 절차로 선택하고 Kaggle은 최종 확인에 사용한다.
- 이번 작업에서는 BM25 실행/재튜닝을 하지 않았다. Kaggle 0.42088은 v1 cleaning 결과이며 v3 성능은 아직 측정되지 않았다.
