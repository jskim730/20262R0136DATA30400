# AWS E5-large 산출물 로컬 검증

2026-11-05. 사용자가 내려받아 `runs/encoder_e5_large_processed/`에 배치한 전체 run을
공유 `verify_encoder_run()`으로 로컬 CPU에서 검증했다. 결과는 `verified`, `full=true`다.

- 제공 원본 7개 크기/SHA-256 검증 통과.
- encoder manifest에 기록된 산출물 SHA-256 전부 일치.
- 현재 확정 전처리 데이터 3개 SHA-256/provenance와 일치. 전체 행 수와 ID 순서 일치.
- 상품 `[50000,1024]`, train 리뷰 `[20000,5,1024]`, test 리뷰 `[19858,5,1024]` 확인.
- 저장 배열 float32, NaN/Inf 없음, 단위 norm 확인(atol=1e-5).
- 보조 `queries.npy`가 개별 리뷰 벡터의 정규화 평균과 일치(atol=1e-6).
- 폴더 15개 파일, 합계 1,185,494,686 bytes. 중첩 없이 기본 dense/LTR config가 참조하는 위치다.

모델은 `intfloat/e5-large-v2`, revision `f169b11e22de13617baa190a028a32f3493550b6`.
AWS 계산 정밀도는 bfloat16, 저장은 float32. 기록된 전체 실행 시간은 669.719126196초다.
이는 AWS 산출물을 로컬에서 검증한 것이며 로컬 재인코딩은 아니다.

이번 검증에서 검색 평가/집계 방식 선택/후보 생성/MLP 학습은 수행하지 않았다.
후속 비교에서는 이 고정 벡터로 mean/max/top2/top3를 평가한다.
