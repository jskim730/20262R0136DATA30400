# BGE v2-m3 GT category pilot 결과 분석

이번 설정의 BGE zero-shot reranking은 Hybrid 순위를 크게 악화시켰다. 정확한 후보 category를 추가해도 개선은 확인되지 않았다. 다만 category 추가 효과의 불확실성이 커서, category 정보 자체가 항상 해롭다는 결론은 아니다.

## 검증과 평가 범위

- 원본: `C:/Users/carpe/Downloads/bge_v2_m3_gt_v1_pilot_results.zip`.
- ZIP SHA-256: `6094b35d277878dad4baf473bea5f78b063b7b96c124ae78aa7818a7dd437be9`.
- 원본 5개 결과 파일을 `runs/bge_v2_m3_gt_v1_pilot/`에 그대로 보존했다. 별도 import receipt에 파일별 SHA-256을 기록했다.
- CRC 정상, 200/200 queries 완료. 실제 채점한 37,486개 score가 모두 유한하다. 제외 위치의 `-inf`는 후보 mask이며 오류가 아니다.
- 제공한 입력 ZIP의 모든 manifest hash, 실제 결과의 입력 배열/설정, 실행 identity를 확인했다. 독립적인 전체 정렬로 결과 지표와 bootstrap 비교를 재계산해 원본 summary와 일치했다.
- Query는 같은 inner pilot 200개다. 기존 Hybrid Top-200 중 GT category가 있는 후보만 두 조건에 동일하게 남겼다. Query당 후보 수는 47–162개, 평균 93.715개이며, 고유 상품은 10,755개다.
- Category는 canonical train_gold에서 제공된 후보 상품 GT다. 예측 category와 query GT category는 모델 입력에 사용하지 않았다.
- 후보 내 정답은 193/200개다. 원래 후보 안에 있던 정답은 제거하지 않았고, 원래 후보 밖인 7개도 평가 실패에 포함했다.
- 기존 Qwen text 점수의 파일 hash와 상품/쿼리 정렬을 검증한 뒤 같은 후보 mask로 다시 평가했다. Qwen 재추론이나 Qwen GT-category 실험을 수행한 것은 아니다.

## 주요 결과: 같은 GT 후보 집합

| 방법 | Recall@1 | Recall@5 | Recall@10 | 정답 수 @10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Hybrid | 39.0% | 65.5% | 76.0% | 152/200 | 0.4918 |
| Qwen 0.6B text, 기존 점수 재평가 | 39.0% | 67.0% | 76.5% | 153/200 | 0.5041 |
| BGE text | 7.0% | 20.5% | 33.0% | 66/200 | 0.1311 |
| BGE + 후보 GT category | 7.5% | 20.5% | 30.5% | 61/200 | 0.1362 |

이전 Qwen 전체 후보 실험의 Hybrid 59.5%, Qwen text 62.5%와 위 수치는 후보 집합이 다르다. GT가 있는 상품만 남기는 것은 실제 unlabeled catalog에서 그대로 이용할 수 있는 검색 개선이 아니다. 이번 비교는 이 제한된 후보 집합에서의 비교이며 최종 50,000개 상품 성능이 아니다.

### BGE 자체의 하락

- Hybrid가 맞히던 쿼리 96개를 BGE text가 놓쳤고, Hybrid가 놓치던 쿼리 10개를 새로 맞혔다. 순감 86개, **−43.0%p**다.
- Paired bootstrap 95% 구간은 **−51.0~−34.5%p**다. 작은 pilot에서의 우연한 수 개 차이로 설명되는 수준이 아니다.
- 정답이 후보에 있는 193개에서 정답 순위 중앙값은 Hybrid 3위, Qwen text 2위, BGE text 17위, BGE GT category 17위다.
- BGE가 놓친 기존 Hybrid 성공 96개 중 다수는 경계인 11위 정도의 하락에 그치지 않았다. 쿼리별 순위는 `analysis_ranks.npz`에 보존했다.

### Category 추가 효과

- Category를 추가하면서 새로 맞힌 쿼리는 8개, 새로 놓친 쿼리는 13개다. 순감 5개로 **−2.5%p**다.
- Paired bootstrap 95% 구간은 **−7.0~+2.0%p**로 0을 포함한다. 이번 조건에서 개선을 확인하지 못했지만 category의 일반적인 유해성을 확정하지 않는다.
- Recall@1은 7.0→7.5%, MRR@10은 0.1311→0.1362로 조금 올랐다. 모든 순위 지표가 일관되게 악화된 것은 아니다.

## 원인 진단

### 1. Category 수준의 관련성과 정확한 상품 식별이 다르게 움직였다

정답이 후보 안에 있는 193개 쿼리에서, 상위 10개 중 정답과 같은 전체 category path를 가진 상품 비율은 BGE text **56.48%**, BGE GT category **59.64%**다. Top-1 상품의 경로 일치율도 **60.62→63.73%**로 올랐다. 하지만 정확한 상품 Recall@10은 줄었다.

Category 추가에 따른 평균 raw score 변화는 정답 +0.771, 같은 경로의 오답 +0.911, 다른 경로의 오답 +0.674였다. Raw score는 확률이 아니며 서로 다른 모델 간 절댓값 비교에 쓰지 않는다. 여기서는 동일 BGE의 조건 간 변화만 보았다. 같은 category의 여러 오답도 함께 올라갈 수 있으므로, 정확한 경로를 붙인다는 사실만으로 정답 상품과 유사 상품이 분리되지는 않는다.

동일 경로 후보 사이에서 정답 순위 중앙값도 BGE text 7위, GT category 8위다. Hybrid와 Qwen text는 각각 2위다. 이 통계는 평가 후 진단용이며 query GT를 모델에 제공한 것이 아니다.

### 2. 길이 초과만으로는 하락이 설명되지 않는다

- 길이를 줄인 pair는 229/18,743개, **1.22%**다. A/B의 본문 token ID와 예약 예산은 동일하다.
- 정답 pair가 잘린 쿼리는 후보 내 정답 193개 중 3개다.
- 후보 중 어느 pair도 잘리지 않은 **177개 쿼리**에서도 Hybrid Recall@10 **75.14%**, Qwen text **76.27%**, BGE text **36.16%**, BGE GT category **32.20%**다.
- 따라서 2,048-token 제한을 늘리는 것만으로 이번 큰 차이가 해결될 것이라는 근거는 없다.

### 3. 상품 본문 길이와 BGE 점수가 함께 움직였다

정답이 후보 안에 있는 쿼리별로 후보 상품 본문 token 수와 모델 점수의 Spearman 상관을 계산하고 평균했다.

| 방법 | 평균 쿼리 내 길이–점수 상관 |
|---|---:|
| Hybrid | −0.008 |
| Qwen text | +0.048 |
| BGE text | +0.432 |
| BGE GT category | +0.456 |

BGE가 더 긴 상품 본문을 높은 점수로 평가하는 경향과 일치한다. 길이와 실제 상품 관련성의 관계를 통제한 실험은 아니므로, 길이가 성능 하락을 유발했다고 확정할 수는 없다. 입력 형식과 과제 적합성을 점검할 근거다.

### 4. 확인한 범위에서 단순 평가 오류는 발견되지 않았다

- 공식 BGE 사용법과 같은 `AutoModelForSequenceClassification`의 pretrained scalar head와 높은 score 우선 정렬을 사용했다. 공식 설명: https://huggingface.co/BAAI/bge-reranker-v2-m3#using-huggingface-transformers
- Sigmoid는 단조 증가 함수이므로 적용하지 않은 것이 순위 하락 원인은 아니다.
- 반대로 낮은 score부터 정렬하면 BGE text Recall@10은 **2.5%**, GT category는 **2.0%**다. 단순한 score 부호 반전으로 해결되지 않는다.
- 후보 mask, 입력 identity, score 배치 복원, 독립 순위 재계산을 점검했다. 관련 CPU 테스트 6개도 다시 통과했다.
- 이는 Colab의 pretrained FP16 GPU 연산을 FP32 또는 별도 공식 라이브러리로 재추론해 수치 대조한 것은 아니다. 커널이나 정밀도에 관한 모든 가능성을 배제한 검증으로 해석하지 않는다.

현재 가장 타당한 해석은 **이 BGE zero-shot 모델과 현재의 리뷰 5개/상품 필드 입력 조합이 정확한 상품 ID 판별에 잘 맞지 않았다**는 것이다. 어떤 학습 데이터나 특정 내부 메커니즘 때문에 실패했는지를 이번 결과만으로 분리하지는 못한다.

## 속도

- 전체 추론 루프 **24.25분**, **25.77 pairs/s**, Tesla T4 FP16이다.
- 실제 모델 입력 평균 823.60 tokens, padding efficiency 99.30%다. 선택된 batch는 8이다.
- 종료 시 전체 GPU 사용량 약 1.78GiB, 이번 실제 추론의 PyTorch peak allocated 약 1.50GiB다.
- 기존 Qwen의 8.83 pairs/s에 비해 관측된 pair 처리량은 약 **2.92배**다. 모델, tokenizer, 입력과 후보 집합이 모두 완전히 같은 통제 속도 실험은 아니다.
- 총 시간이 Qwen 150.92분보다 크게 짧은 이유에는 더 높은 처리량과 채점 pair 수 80,000→37,486 감소가 함께 들어 있다.

## 판단과 다음 실험

현재 BGE zero-shot을 Hybrid의 최종 순위 대체용으로 채택할 근거는 없다. GT category를 문서 끝에 붙이는 방식도 이번 모델에서는 개선을 입증하지 못했다. 이 결과는 category classifier의 정확도 문제 때문이 아니다.

이번 실험은 BGE를 이 과제로 학습한 결과가 아니므로 epoch를 늘려야 한다는 결론도 아니다. 다음에 reranker를 학습한다면, 정답 상품과 동일 category의 혼동하기 쉬운 상품을 구분하도록 과제용 hard negatives를 사용하는 실험이 타당하다. BGE의 빠른 추론은 비용 측면의 장점이지만 파인튜닝 후 품질은 별도로 검증해야 한다.

Category 효과를 더 확인하려면 과제에서 충분한 판별력을 확보한 모델에 대해 동일 후보, 동일 본문, 후보 GT category 유무만 비교한다. Qwen text의 같은 후보 집합 기준 결과는 확보했지만 Qwen GT category 조건은 아직 실행하지 않았다. 이번 200개 pilot은 이미 분석에 사용했으므로, 여기서 선택한 입력/설정의 일반화는 별도 평가 쿼리에서 확인해야 한다.

## 종료 및 보존 기록

사용자의 정리 요청에 따라 이번 BGE zero-shot 실험을 종료하고, 전용 구현·CLI·분석 스크립트·실행 config·테스트·Colab 노트북·입력 ZIP·전용 tokenizer 캐시를 삭제했다. 과거 실행 안내와 사전 점검 보고서도 정리했다. 위 검증과 수치는 삭제 전에 완료한 분석 기록이다. 기존 Qwen/Hybrid/category 실험과 별도의 BGE 임베딩 baseline은 보존했다.

- 결과와 교훈: 이 보고서 및 `reports/bge_v2_m3_gt_v1_pilot_20261109.json`.
- 보존 폴더: `runs/bge_v2_m3_gt_v1_pilot/`.
- 원본 결과 5개: `summary.json`, `progress.npz`, `evaluation_inputs.npz`, `config.json`, `batch_benchmark.json`.
- 추가 기록: `import_receipt.json`, `experiment_manifest.json`, `analysis_ranks.npz`, `cleanup_receipt.json`.
- 실행 당시 model/revision/seed/정밀도/길이와 GT 출처, 원본 파일 hash를 보존했다. 삭제 파일 목록과 기존 파일 변경 여부는 cleanup receipt에 기록했다.
- 저장된 점수와 후보·정답·mask·상품 순서를 이용한 지표 재계산은 가능하다. 전용 구현과 입력 ZIP을 제거했으므로 pretrained 추론을 그대로 재실행할 구성은 남기지 않는다.
- Downloads의 원본 결과 ZIP은 그대로 두었다. 정리 과정에서 추가 모델 추론이나 학습은 수행하지 않았다.

이 실험의 교훈은 **현재 BGE zero-shot과 입력 구성에서 GT category 단순 추가가 정확한 상품 식별을 개선하지 못했다**는 것이다. BGE의 모든 활용이나 category 정보 자체의 가능성을 배제하는 결과로 확대 해석하지 않는다.
