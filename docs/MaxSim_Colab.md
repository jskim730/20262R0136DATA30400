# E5-LoRA MaxSim 재정렬 실험

## 비교 설계

현재 전처리와 E5-large-v2 LoRA epoch 3으로 생성한 단일 벡터를 사용해 카탈로그 50,000개에 대해 Top-3 리뷰 집계의 상위 100개를 구한다. 후보 목록을 고정하며 정답 상품의 추가나 category 필터링은 적용하지 않는다.

| 조건 | 리뷰 한 개와 상품 한 개의 점수 |
|---|---|
| `archived_dense` | 기존 BF16 인코딩에서 저장한 정규화 mean pooling 벡터 간 cosine |
| `same_pass_mean` | Colab FP16의 동일 hidden state를 평균하고 정규화한 벡터 간 cosine |
| `maxsim` | Colab의 같은 hidden state에서 각 리뷰 토큰의 상품 토큰 최대 cosine을 구한 뒤 평균 |

세 조건 모두 5개 리뷰 중 점수가 높은 3개를 **후보별로** 선택하고 평균한다. 두 Colab 조건은 같은 tokenizer, E5 prefix, 512-token truncation과 attention mask를 쓴다. Prefix와 special token은 기존 pooling에 맞춰 두 조건에 포함한다. 카탈로그 행 순서로 동점을 처리한다.

리뷰 $r$과 상품 $p$의 MaxSim 점수는 다음과 같다. $q_i$와 $d_j$는 FP32에서 각각 L2 정규화한 토큰 벡터이며 T4 실행에서는 FP16으로 저장한다. 상품 padding은 최대값 계산에서 제외한다.

$$s(r,p) = \frac{1}{|r|} \sum_{i=1}^{|r|} \max_{1 \le j \le |p|} q_i^\top d_j$$

ColBERT의 리뷰별 합계를 리뷰 길이로 나눴다. 리뷰 한 개의 상품 순위에는 양의 상수 배율만 생기며, 길이가 다른 리뷰를 모아 Top-3를 선택하는 단계에는 영향을 준다. E5의 최종 hidden state 1,024차원을 그대로 쓰고 ColBERT 전용 projection과 추가 학습은 이 실험 범위 밖이다. [ColBERT 논문](https://arxiv.org/abs/2004.12832)

## 보존한 입력 기록

E5 기반 Colab 실행 파일을 정리했다. 후보 배열과 입력 manifest는
`runs/e5_maxsim_colab_input_provenance/`에 있다. 새 학습 경로는
[Contriever MaxSim](Contriever_MaxSim_Curriculum.md)을 사용한다.

## 평가 기준

| 분할 | 쿼리 | 기존 dense Recall@10 | 후보 Recall@100 |
|---|---:|---:|---:|
| Pilot | 200 | 57.00% | 88.00% |
| Inner validation | 1,600 | 60.94% | 89.56% |
| Outer development | 4,000 | 60.75% | 89.55% |

주 비교는 outer의 `maxsim_vs_same_pass_mean`이다. Recall@10 변화와 paired bootstrap 95% 구간, 새로 맞힌 쿼리 수와 새로 놓친 쿼리 수를 함께 본다. `maxsim_vs_archived_dense`는 기존 파이프라인 대비 변화이며 `same_pass_mean_vs_archived_dense`는 Colab 재인코딩의 영향에 대한 대조군이다. 후보에 정답이 없는 쿼리는 모든 조건에서 실패로 세므로 위 Recall@100이 재정렬의 상한이다. Outer는 과거 실험에서 사용한 개발 분할이다.
