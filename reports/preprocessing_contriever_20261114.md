# Contriever 토크나이저 전처리 검증

`facebook/contriever-msmarco`의 revision `abe8c1493371369031bcb1e02acb754cf4e162fa`를 사용했다. 기존 기본 정제와 상품 중복 정리 규칙을 적용하고, 마지막 `[UNK]` 구간 정규화에서 Contriever 토크나이저를 로드했다.

| 데이터 | 행 수 | 기존 전처리 JSON과 SHA-256 일치 | 정규화 통계 일치 |
|---|---:|:---:|:---:|
| catalog | 50,000 | 예 | 예 |
| train_gold | 20,000 | 예 | 예 |
| test_queries | 19,858 | 예 | 예 |

두 토크나이저의 어휘 파일, 로드된 fast tokenizer의 토큰화 규칙, 특수 토큰과 `[UNK]` ID가 일치했다. 원본 파일 7개의 해시를 실행 전후에 확인했고, 상품·쿼리 순서와 ID, 라벨 및 메타데이터가 보존되었음을 검증했다.

재실행은 프로젝트 루트에서 아래 명령을 사용한다. 처음 실행하는 환경에서는 `--download-tokenizer`를 추가하면 공개 토크나이저 파일을 내려받고 해시를 검증한다.

```powershell
& .\.venv\Scripts\python.exe scripts/preprocess.py --config runs/preprocessing_contriever_20261114.json
```

실험 결과는 `data/processed/contriever`에 저장했다. 기존 Contriever 평가에 사용한 데이터 해시와도 일치한다. 평가 입력 및 outer split을 확인했으며 임베딩과 검색은 다시 실행하지 않았다.
