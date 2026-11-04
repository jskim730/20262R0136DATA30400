# LTR 구현 검증 (2026-11-04)

LambdaMART와 frozen E5 MLP head 실행 경로를 CPU에서 검증했다.
이 기록은 성능 우열이나 최종 모델 선택의 근거가 아니다.

- 전체 테스트 **43개 통과**, 그중 신규 LTR 10개.
- 원본 7개 파일 SHA-256 확인. 기존 데이터와 baseline config/결과는 변경하지 않았다.
- 실제 train 128 query × 전체 catalog 50,000개, dense@1000 ∪ BM25@1000 후보 210,854쌍.
- 기존 Dense Top-2 및 BM25의 top-10 순위가 첫 128 query에서 각각 정확히 재현됨.
- 6개 조건 × 2-fold = 12개 fold 실행 완료. Tree 상한 8, MLP 상한 2 epochs의 제한 smoke 설정.
- LambdaMART와 interaction MLP refit 후 test 16 query의 preview CSV를 각각 생성·검증.
- CSV 11열, query 순서, catalog ID 존재, 행당 10개 고유 상품 확인.
- query group split, train-only 표준화, candidate miss 실패 처리, 리뷰 순서 불변성,
  padded gradient 차단, projection gradient 전달, 실제 LightGBM metric/reload 검증.
- MLP epoch 중단/재개 결과가 연속 실행과 CPU에서 bitwise 동일; optimizer/scheduler/RNG 포함.
- 완료된 CV 재개 시 fold artifact hash 검증 후 재학습 없이 복구.
- Python 3.10 구문, notebook code cell 구문, AWS용 Bash 구문 검사 통과.

기본 실험 config의 5-fold/30-epoch/600-tree 전체 실험을 수행한 것은 아니다.
AWS GPU, 자동 batch 측정, BF16/FP16, GPU 재개 동등성, 전체 데이터 성능과 Kaggle 점수는 미검증이다.
E5 backbone은 고정되어 있다. 전체 backbone fine-tuning은 이번 구현 범위에 포함하지 않았다.

실험 설계 및 실행: [LTR 실험·AWS 안내](../docs/LTR_실험과_AWS_실행.md).
기계 검증 기록과 코드/결과 해시: [JSON 기록](ltr_validation_20261104.json).
현재 유효 smoke 산출물은 이름이 `_20261104_v2`로 끝나는 runs 폴더다.
개발 중 초기 실행은 별도 보존했다. Test encoder 해시의 config 전사 오류는 검증에서 탐지한 뒤
원래 검증 manifest 및 실제 파일 해시와 대조해 수정했고, v2에서 train/test/CV/refit/predict를 다시 검증했다.

Windows 샌드박스의 임시 디렉터리 권한 오류 때문에 전체 테스트는 프로젝트 내 TEMP/TMP로
다시 실행했다. 테스트 로직이나 기존 baseline 코드를 우회·수정하지 않았다.
