# 확정 전처리 데이터 생성 기록

원본 검증 → 기본 cleaning → catalog 중복/장식 정리 → tokenizer-aware 정규화를 단일 코드로 실행했다.
중간 버전 데이터는 필요하지 않으며, 확정한 데이터의 기대 SHA-256과 세 JSON의 바이트 일치를 검증한다.

- 출력: `data/processed/contriever`

| 대상 | 행 수 | Raw 대비 변경 행 | 기대 해시 일치 |
|---|---:|---:|---|
| catalog | 50,000 | 10,635 | 확인 |
| train_gold | 20,000 | 11,652 | 확인 |
| test_queries | 19,858 | 11,893 | 확인 |

```powershell
& .\.venv\Scripts\python.exe scripts/01_preprocess.py
```

원본은 data/raw/, 결과는 data/processed/이며 일반 검색/인코딩/학습은 전처리 데이터를 기본으로 읽는다.
최초 tokenizer 파일 준비에는 --download-tokenizer를 사용한다. 고정 revision과 파일 해시를 검증하며 리뷰는 외부로 보내지 않는다.
기존의 올바른 출력은 검증 후 재사용한다. 독립 재현은 --output-dir data/reproduction --report-stem reports/preprocessing_reproduction으로 실행한다.
임베딩·검색·학습·튜닝은 수행하지 않았다. 기존 raw 벡터/캐시는 확정 입력과 호환되지 않으므로 다시 만들어야 한다.
