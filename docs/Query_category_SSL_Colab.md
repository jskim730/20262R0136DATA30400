# 리뷰 query의 category path 예측과 SSL

상품 입력용 DeBERTa 실험은 삭제했고 필요한 계층 분류·체크포인트 유틸리티만
`src/review_matching/category_hierarchy.py`에 분리했다. 현재 실험은
`12_query_category_deberta_ssl_colab.ipynb`이며, 세 loss 비교를 반복하지 않고
DeBERTa-v3-large 계층 분류기 하나를 학습한다. 현재 retriever의 adapter와 category head는 사용하지 않는다.

## 데이터와 모델

- 라벨 query 20,000개를 category별 층화하여 train 18,000 / validation 2,000으로 분리한다(seed 42).
- 라벨 없는 `test_queries` 19,858개를 SSL에 사용한다. 과제 검토 문서의 제공 데이터 사용 허용 범위에 해당한다.
- validation은 supervised loss, pseudo-label 생성 대상, consistency loss에서 모두 제외한다.
- 입력은 query에 있는 리뷰 text 5개뿐이다. item_id, 상품 title/feature, 정답 category 문자열을 넣지 않는다.
- `[B,5,L] → [B*5,L,H] → 각 리뷰 CLS [B,5,H] → 평균 [B,H]`로 처리한다.
  리뷰마다 최대 512 token이다. 리뷰 5개 전체를 한 512-token 문자열로 합치지 않는다.
- backbone 전체를 학습한다. review CLS/mean-token pooling은 config로 선택한다. retrieval prefix/L2 정규화는 없다.
- 기본 `conditional` head는 깊이별 13/38/136/500개 node logit을 만들고 같은 부모의 자식끼리 softmax한다.
  네 조건부 log probability의 합으로 모든 500 leaf의 joint probability를 구한다. 중간에 greedy 경로를 고정하지 않는다.
  정답 leaf NLL은 네 단계 조건부 cross entropy의 합이다. 단일 자식 가지는 loss 0이다.

## 학습 순서

1. Supervised 5 epoch: 18,000개 라벨로 학습하고 validation full-path Top-1로 best를 저장한다(NLL tie-break).
2. Best 모델을 eval/no-grad teacher로 사용해 라벨 없는 query 전체의 확률을 저장한다.
3. Full-path confidence ≥ 0.95인 query만 SSL loss에 사용한다.
4. Student는 teacher checkpoint에서 시작한다. 정답 query의 supervised loss를 계속 사용하며,
   unlabeled query에서 무작위 4개 리뷰 + training dropout으로 만든 view를 학습한다.
5. 최대 2 round × 2 epoch. 매 round 현재 validation best로 teacher를 갱신한다.
   SSL이 개선되지 않으면 이전 best를 유지하고 같은 teacher로 반복하지 않는다.
   선택된 pseudo-label이 없으면 그 사실을 기록하고 SSL을 중단한다.

`L = L_supervised + ramp * (lambda_p * L_pseudo + lambda_c * KL(p_teacher || p_student))`.

기본값은 `lambda_p=1`, `lambda_c=0.5`, ramp 200 optimizer updates, SSL 학습률은 supervised의 0.5배다.
Pseudo loss는 teacher argmax leaf NLL이다. Conditional head에서는 각 계층 path에 학습 신호가 전달된다.
Teacher 확률은 detach하며 student backbone/head에만 gradient가 흐른다.
Unlabeled batch는 선택 전 전체 batch 크기로 나눈다. 낮은 acceptance의 신호를 과도하게 키우지 않는다.
Teacher가 항상 리뷰 5개를 보고 student가 4개를 보는 설정은 이 프로젝트의 heuristic이며,
드물게 유일한 단서가 빠질 수 있다. `strong_review_count=5`면 리뷰 삭제 없이 dropout view만 사용한다.

Confidence filtering과 다른 view 사이의 예측 일치라는 원리는
[FixMatch 논문](https://arxiv.org/abs/2001.07685)을 참고했다. 이미지 augmentation이나 online teacher를
재현한 구현은 아니다. 여기서는 round별 frozen teacher와 review subset, 추가 soft KL을 사용한다.
EMA teacher를 메모리에 별도로 두지 않아 GPU에 full DeBERTa 두 개를 적재하지 않는다.

## Colab 실행

1. `runs/query_category_ssl_colab_upload.zip`을 Google Drive에 올린다.
2. 새 노트북 `notebooks/12_query_category_deberta_ssl_colab.ipynb`를 Colab에서 연다.
3. GPU 런타임을 선택하고 Drive의 ZIP 경로, RUN_ID를 지정한다.
4. 패키지 설치/무결성 검증 → smoke → full 학습 → 전체 query 예측 → 결과 ZIP 순서로 실행한다.

GPU를 할당받지 못하면 full DeBERTa 학습을 진행하지 않는다. 실제 GPU 종류/속도/최대 메모리는 로컬 CPU 검사로 확인할 수 없다.
기본 microbatch=1은 **query 1개=review 5개**다. Effective batch=32 query이며 gradient accumulation을 쓴다.
기본 evaluation batch=2 query다. OOM이면 evaluation batch=1, 이후 max_length를 조정하여 새 RUN_ID로 실행한다.
Max length를 줄이면 긴 리뷰의 단서가 줄 수 있으며 truncation 통계가 기록된다.
완료된 stage의 optimizer resume 파일은 기본 삭제하지만 best model은 보존한다.
Full model 하나 약 1.7GB, 진행 중 optimizer 포함 checkpoint 약 5GB와 atomic temporary 파일,
stage별 best 및 모델 cache를 고려해 Drive 여유 공간은 25GB 이상을 권장한다(실제 가용 공간 확인).

CLI 예시(Colab ZIP 추출 폴더 기준):

```bash
python scripts/query_category_ssl_colab.py verify --bundle .
python scripts/query_category_ssl_colab.py train --bundle . --output /content/drive/MyDrive/query_category_ssl/smoke_v1 --smoke
python scripts/query_category_ssl_colab.py train --bundle . --output /content/drive/MyDrive/query_category_ssl/full_v1
python scripts/query_category_ssl_colab.py train --bundle . --output /content/drive/MyDrive/query_category_ssl/full_v1 --resume
python scripts/query_category_ssl_colab.py label --bundle . --output /content/drive/MyDrive/query_category_ssl/full_v1
```

재실행할 때는 같은 config/data/code/environment에서 `--resume`을 쓴다. 학습률·입력 길이·split 등 변경은 새 RUN_ID를 사용한다.
Resume에는 model/optimizer/scheduler/scaler/RNG와 epoch 내부 위치가 저장된다.
Teacher cache는 checkpoint/data/code 해시를 검사한다. Backbone은 공개 pretrained checkpoint의 고정 revision을 사용한다.
상품용 코드 정리 전 ZIP으로 시작한 run은 새 코드와 해시가 다르므로 새 ZIP/새 RUN_ID를 사용한다.
외부 서비스에 리뷰를 보내거나 LLM API로 가공하는 코드는 없다.

## 결과 해석과 다음 단계

Full-path Top-1/Top-3, macro F1, prefix별 accuracy, NLL/ECE, confidence별 precision/coverage,
round별 pseudo acceptance와 leaf 분포를 기록한다. Prefix accuracy는 선택한 leaf의 조상 경로 기준이다.
Confidence 0.95가 실제 정확도 95%를 보장하지는 않는다. Validation의 confidence/precision 관계도 함께 확인한다.
학습 단계 전후 기록은 별도 baseline sweep이 아니라 성공한 checkpoint를 보존하고 SSL 효과를 판단하기 위한 기록이다.

`query_predictions.json`은 query_id/category path/confidence/split만 저장하며 리뷰는 포함하지 않는다.
`query_predictions.npz`에는 모든 500 leaf log probability가 있다. 라벨 데이터에도 실제 모델 예측을 저장하며 gold를 덮어쓰지 않는다.
Train 예측은 in-sample, validation은 선택에 사용했음을 표시한다.
Unlabeled pool 포함 여부와 선택 모델이 실제 SSL stage인지 별도 표시한다(모든 pool query가 threshold를 통과했다는 뜻은 아니다).
이는 OOF 예측이 아니다. 이후 retrieval stage-2 평가에서 train query의 예측을 OOF라고 간주하거나
새 18k 학습에 들어간 query를 기존 4k retrieval holdout이라고 간주하면 안 된다.

2,000개는 epoch/round 선택에 사용하는 development validation이다. 절대 성능을 높이려는 현재 목적에 맞지만,
여러 차례 선택한 뒤의 수치를 독립 최종 평가라고 해석하지 않는다. 검색 성능 향상 여부는 이후 별도 확인해야 한다.
