# Dense query category 보강 진단

> 과거 E5 v2 진단 설정이다. 실행 진입점은 정리했고 [실측 결과](../reports/query_category_dense_v1_analysis_20261110.md)를 보존한다.

`notebooks/11_query_category_dense_colab.ipynb`와 `runs/query_category_dense_colab_upload.zip`을 사용한다.
ZIP을 `MyDrive/query_category_dense_colab/`에 올리고 노트북을 Colab GPU 런타임에서 연다.
`MODE='smoke'` 성공 후 `'full'`로 바꾼다. 학습은 없으며 원본 E5와 기존 retrieval LoRA를 동결하여 추론만 한다.

## 통제한 조건

- BM25 진단에서 사용한 같은 query 2,000개: 기존 validation에서 1,000개, outer에서 1,000개.
- 설정 선택은 calibration 1,000개에서만 한다. 평가 1,000개는 기존에 탐색한 개발 데이터다. 독립적인 최종 holdout은 아니다.
- 원본/processed 입력, query ID 순서, adapter/head/상품·리뷰 벡터의 SHA-256을 로컬 패키징 시 검증한다.
- 카탈로그는 기존 **50,000개 상품 벡터** 그대로다. 상품을 다시 인코딩하거나 category 라벨을 붙이지 않는다.
- 모든 조건에서 리뷰를 각각 인코딩한다. `[B,5,1024] @ [1024,50000] -> [B,5,50000]` 뒤
  상품별로 리뷰 similarity 상위 3개의 평균을 사용한다. 리뷰 선택은 candidate-dependent이며 항상 다섯 리뷰가 입력된다.
- query prefix `query: `, mask-mean pooling, FP32 L2 normalization, 최대 512토큰을 유지한다.

## 비교 방법

1. `baseline`: 원본 리뷰 다섯 개를 현재 Colab precision에서 다시 인코딩한다.
2. `oracle_text_d2/d4`: 정답 prefix를 `Product category: {path}\n{review}`로 각 리뷰 앞에 붙여 재인코딩한다.
3. `predicted_text_d2/d4`: 동일한 형식에 기존 **리뷰 category 보조 head**의 예측 prefix를 넣는다.
   새 query 분류기를 학습한 결과가 아니다. 예측에는 원래 리뷰 벡터만 사용한다.
4. `oracle/predicted_mix_d2/d4`: category 텍스트를 같은 encoder의 query 역할로 따로 인코딩한다.
   각 리뷰에 대해 `normalize((1-alpha)*review_vector + alpha*category_vector)`를 계산한다.
   alpha=0.1/0.25/0.5를 비교한다. `[B,5,D]`와 `[B,1,D]`의 broadcasting이며, 이후 Top-3 집계는 동일하다.
5. `shuffled_text_d4`: 정답 경로를 query 사이에서 섞어서 같은 형식으로 추가하는 control이다.
6. 예측 조건에는 confidence >=0.8일 때만 보강하고 나머지는 baseline 순위를 쓰는 정책도 비교한다.
   confidence는 해당 깊이의 최대 marginal probability다.

Oracle는 gold path를 이용하는 진단이며 실제 미지 query에서 사용할 수 있는 성능이 아니다.
2단계 prefix와 전체 경로는 별도 조건이다. 각 깊이의 marginal argmax를 예측하므로 서로 다른 깊이의 예측들이
항상 하나의 전체 경로에 속한다고 가정하지 않는다. 한 조건에서는 지정한 깊이의 유효 prefix 하나만 사용한다.

이번 실험은 새 backbone 학습 없이 현재 dense retriever에서 보강 방식의 효과를 보는 것이다.

## 정밀도와 잘림

가중치는 FP32로 로드하고 native BF16 GPU는 BF16, T4 등은 FP16 autocast를 사용한다.
제품 벡터는 원래 BF16 encoder 실행에서 얻어 FP32로 저장한 벡터를 유지한다. Ranking은 FP32이며 TF32는 사용하지 않는다.
모든 비교의 기준은 **동일한 새 런타임에서 재인코딩한 baseline**이다.
원래 cached 리뷰와 새 baseline의 cosine/최대 오차/순위 변화를 별도 기록한다. 큰 차이가 나면 입력·adapter·dtype를 확인하도록 중단한다.
cosine 하한 0.995는 잘못된 재현을 탐지하는 configurable audit 기준이며 loss나 벡터를 보정하는 값이 아니다.

category는 앞에 넣어 512토큰 truncation에서 경로가 뒤에서 사라지는 문제를 줄인다.
대신 긴 리뷰의 남는 token budget은 줄어들 수 있다. 각 조건의 truncated text 수와 제거 토큰 수를 결과에 저장한다.
벡터 혼합 조건은 리뷰 텍스트를 다시 자르지 않는다.

## 실행과 재개

기본 encode batch는 16, ranking batch는 16이다. GPU 메모리가 부족하면 batch를 낮추고 새 RUN_ID를 사용한다.
Smoke는 calibration/evaluation 각 8개지만, 상품 카탈로그 50,000개는 유지한다. 성능은 full 결과로 판단한다.

결과는 `MyDrive/query_category_dense_colab/runs/<RUN_ID>[_smoke]/`에 저장한다.
query 32개 단위로 embedding cache와 진행 상태를 저장하므로, 중단되면 동일 설정의 `RESUME=True`로 재개한다.
완료한 조건의 encoding/ranking은 재사용한다. 모델·optimizer checkpoint를 저장하는 학습 실험은 아니다.
설정·코드·환경 버전·실제 dtype이 바뀌면 기존 run을 재개하지 않는다. 새 RUN_ID를 사용한다.

업로드에는 선택된 2,000개 query의 리뷰와 고정 상품 벡터, 기존 adapter/head가 들어 있다.
이 리뷰는 사용자의 Colab 런타임에 로드한 로컬 모델로만 처리한다. 외부 LLM inference API를 호출하지 않으며 콘솔에 텍스트를 출력하지 않는다.
원본 E5 기본 가중치와 tokenizer는 고정 HF revision에서 내려받는다. Drive 여유 공간은 입력/실행 cache를 포함해 약 2GB 이상을 권장한다.

## 결과

- `summary.json`: 모든 방법의 calibration/evaluation R@1/10/100/200, MRR@10, 선택 결과와 paired R@10 차이.
- `all_ranks.npz`: query별 exact rank, 원본 query row와 gold catalog index.
- `query_categories.npz`: query category 정답/예측/confidence. 예측 시 gold를 입력하지 않는다.
- `embeddings/<condition>.json`: token/truncation 통계, cache hash와 완료 상태.
- 결과 ZIP: 위 작은 JSON/NPZ/로그만 포함한다. 입력 ZIP과 대형 embedding cache, 모델 가중치는 제외한다.

Oracle와 predicted 방법은 calibration에서 각각 선택한다. 서로 다른 recipe의 숫자를 비교하여 category 정확도와 검색 성능의 단조 관계를 주장하지 않는다.
작은 pilot에서 설정을 선택하므로 full 결과도 기존 개발 데이터에서의 진단으로 해석한다.

로컬:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_query_category_dense_colab.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_query_category_dense.py -v
```
