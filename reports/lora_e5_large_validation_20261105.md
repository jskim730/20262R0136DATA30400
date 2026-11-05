# E5-large LoRA 워크플로 로컬 검증

2026-11-05. **전체 E5-large GPU 학습 성능/시간은 측정하지 않았다.**
로컬 PyTorch 2.6.0+cpu, Transformers 4.57.1, PEFT 0.17.1, Accelerate 1.15.0에서 검증했다.
기존 프로젝트 가상환경에 PEFT와 의존성을 추가했으며 PyTorch는 변경하지 않았다.

## 현재 입력에서 직접 확인한 사항

- 원본 7개 파일을 source manifest로 검증했고, canonical processed catalog/train hash를 확인했다.
- catalog 50,000, labeled queries 20,000; product-group split train 14,400 / valid 1,600 / outer 4,000.
- 전체 prefix 기준 category class 수 `[13,38,136,500]`, 최대 자식 수 `[13,10,20,16]`.
- 선택한 `1024→512→각 깊이 output` head의 실제 PyTorch parameter 수는 **877,231**.
- 기존 E5-large/BM25의 artifact hash, source hash, ID 순서를 검사한 뒤 학습 fold 후보만 저장했다.
- 학습 query 14,400개 전부에서 정답이 0번인 서로 다른 후보 8개를 생성하는지 확인했다.
- `runs/lora_e5_large_prepared/`의 8개 artifact hash와 압축 내 payload hash를 모두 확인했다.
- AWS 전송용 압축 `runs/lora_e5_large_prepared.tar.gz`는 **7,460,773 bytes**, 약 7.5 MB다.
  SHA-256은 `b7a9ed6a8ae8170f2ba559c2966238e1fcb5761f6c87eee4fa9955f1a18f4d18`이다.
  이 압축에는 원문 리뷰나 모델 가중치가 없고 후보 인덱스, 학습 category label, ID, split, taxonomy와 manifest가 있다.

## 실행 검증

`tests/test_lora.py` **7개 테스트 통과**. 합성 텍스트와 무작위 tiny BERT에 실제 PEFT LoRA를 적용했다.

1. 전체 prefix ID, 부모별 mask, 잘못된 부모/정답 조합 거절, singleton CE=0.
2. 상품별 Top-2 점수와 scalar 정렬 기준의 일치 및 query/passage 양쪽 backward.
3. negative의 정답 제외·중복 제거·seed 재현성·epoch별 변경·validation query 학습 거절.
4. category 켜기/끄기에서 finite loss, LoRA gradient와 head gradient, frozen base parameter 보존.
   category loss만 역전파해도 LoRA에 gradient가 도달하는지 별도로 확인했다.
5. adapter/head, optimizer, scheduler, scaler와 RNG 저장/복원 후 다음 update가 완전히 일치.
6. 2-epoch smoke, 강제 중단/재개와 연속 학습의 모든 trainable weights가 bitwise 일치.
   epoch 검증에서 강제로 중단한 경우에도 그 직전까지의 optimizer updates를 복원해 완료했다.
   outer 평가, frozen 비교, smoke export 거절, full 경로의 catalog/train/test export도 합성 데이터로 실행했다.
7. 실제 update 후 nonzero adapter를 safetensors로 저장하고 PEFT로 재로딩한 출력이 완전히 일치.

관련 기존 `test_encoding.py`와 `test_dense_topm.py` **14개 테스트 통과**. 합계 **21개**다.
로컬 실행 로그는 `runs/lora_unit_tests_20261105.local.txt`,
`runs/lora_regression_tests_20261105.local.txt`에 있으며 Git 대상에서 제외된다.

새 Python 모듈/CLI/테스트 5개 구문을 검사했다. 새 노트북 19개 셀 중 9개 code cell의 구문을 검사했고,
실행 출력과 execution count가 비어 있음을 확인했다. `git diff --check`도 통과했다.

## 검증의 한계

- AWS L4에서 실제 24-layer E5-large forward/backward, peak VRAM, SDPA/BF16 실행과 전체 처리시간은 미검증이다.
  AWS에서 32-query smoke 후 full을 실행한다. tiny BERT 처리시간을 E5 학습시간으로 환산하지 않는다.
- 실제 데이터로 전체 학습, held-out retrieval 성능 비교, cross-encoder, BM25 결합은 실행하지 않았다.
- GPU float16 scaler나 CUDA RNG/optimizer device 복원은 CPU 검증으로 인증하지 않는다.
- code/config/data identity 변경 시 재개와 후속 export를 거절한다. 실행 당시 코드는 run 폴더에 보관한다.
- outer fold는 이번 gradient/epoch 선택에서 제외하지만 기존 전체-dev 설계 관찰의 영향은 남는다.
- 기존 frozen/LTR 코드와 결과는 보존했고, commit/push는 수행하지 않았다.
