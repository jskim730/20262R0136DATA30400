# 리뷰 기억 (review memory)

작성 2026-11-17 KST. 상태: **구현·로컬 검증 완료. 허용 모델(Contriever) 기반 제출은 서버에서 생성해야 한다.**

## 1. 원리

상품은 두 가지로 표현할 수 있다. 하나는 판매자가 쓴 카탈로그 텍스트, 다른 하나는 그 상품에 이미 달린 리뷰다.
학습 쿼리 20,000개는 각각 한 상품의 리뷰 5개다. 같은 상품에 대해 다른 사람이 쓴 리뷰는
말투(구매자 대 구매자)와 카탈로그에 없는 단서(사용감, 흔한 불만, 별명)를 공유한다.

```
테스트 쿼리 ──(리뷰 TF-IDF 유사도)── 학습 쿼리 ──(정답 라벨)── 상품
```

쿼리–상품 그래프 위에서 이 두 단계 경로를 학습 없이 한 번 따라가는 label propagation(kNN)이다.
이전 GNN(GNRR)은 후보 상품끼리의 카탈로그 임베딩 엣지만 썼고 matched MLP를 넘지 못했다
(outer R@10 67.03% 대 67.23%). 효과가 있는 것은 그 그래프에 없던 쿼리–쿼리 엣지와 라벨 엣지다.

## 2. 규칙 검토

| 과제 규칙 | 이 방법 |
|---|---|
| 제공 데이터만 사용 | 학습 리뷰와 정답 ID만 사용 |
| 외부 수집·숨겨진 테스트 라벨 획득 금지 | 외부 조회 없음. 학습 라벨로 테스트를 예측하는 학습 방법 |
| 테스트 리뷰 사용 | TF-IDF 문서 빈도에 라벨 없이 사용(명시적 허용) |
| 사전학습 모델·외부 LLM | 사용하지 않음 |

Kaggle 점수로 가중치나 임계값을 반복 조정하지 않는다. 값 선택은 dev 비용으로 하고 Kaggle은 확인 1~2회로 제한한다.

## 3. 근거

학습 데이터 안에서는 상품마다 쿼리가 하나뿐이다. 따라서 dev 쿼리에서 자기 자신을 뺀 최근접 학습 쿼리의
정답 상품(X)은 항상 오답이다. 같은 순위기에서 X가 상위에 오는 비율을 dev와 test로 비교했다
(사전학습 모델 없는 BM25 기준).

| X의 BM25 순위 | dev (항상 오답) | test |
|---|---:|---:|
| 1위 | 1.96% | 5.64% |
| top-10 안 | 15.20% | 22.74% |

Kaggle 확인 제출(2026-11-17, public 약 50%): 기준 0.66602 → X를 10위에 넣은 제출 0.67982.
겹치는 상품이 없다면 오를 수 없는 구조이므로 겹침은 확정이다. 예상 손실 약 1.0%p를 더하면
public 쿼리의 약 2.4%를 새로 맞혔다. 기존 제출의 X top-10 비율과 함께 맞추면, TF-IDF 최근접 학습 쿼리가
같은 상품인 테스트 쿼리는 약 17~21%이고 그중 약 87%는 이미 top-10 안이었다(가정 포함 추정).

**주의:** 위 두 Kaggle 제출은 E5-large-v2 기반 순위에서 출발했다. E5-large-v2는 교수님이 사용 불가로
판정했으므로 최종 제출로 선택하지 않는다. 겹침의 존재는 TF-IDF로 고른 상품만 넣어 확인했으므로 기준 순위와 무관하다.

## 4. 구현

- 코드: `src/review_matching/review_memory.py`, 진입점 `scripts/review_memory.py`, 설정 `configs/review_memory.json`.
- 의존성: `environment/requirements-review-memory.txt` (NumPy, SciPy). torch와 GPU가 필요 없다.
- 입력: 검증된 아무 top-10 테스트 제출 CSV. 리뷰 5개를 합쳐 소문자 `[a-z0-9]{2,}` 토큰,
  문서 빈도 2 이상·전체 쿼리의 5% 이하 단어, `(1 + log tf) × (log((N+1)/(df+1)) + 1)`, L2 정규화.
- 동작: 테스트 쿼리마다 학습 쿼리 20,000개 중 코사인 최댓값(동률은 앞 행)을 찾고,
  그 정답 상품이 top-10에 없으면 10위를 바꾼다. `slots`, `min_similarity`로 칸 수와 하한을 바꿀 수 있다.
- 검증: E5 기준 CSV를 입력으로 넣어 0.67982 확인 제출과 **바이트 단위로 같은 CSV**가 나오는 것을
  확인했다(코드 동등성 확인용, 산출물은 runs에 남기지 않음). 단위 테스트 `tests/test_review_memory.py`.

## 5. 실행

로컬 BM25 기준(허용, 모델 없음):

```bash
python scripts/review_memory.py --base-csv runs/bm25_processed_20261106_test_full/bm25_submission.csv \
  --dev-run runs/bm25_v3_fixed_20261104_full --run-id review_memory_bm25_20261117
```

서버 Contriever 기준: `scripts/contriever_submission.py`로 만든 CSV를 그대로 넣는다.

```bash
python scripts/review_memory.py \
  --base-csv runs/contriever_20261116_test/contriever_epoch5_bm25_rrf_submission.csv \
  --run-id review_memory_contriever_epoch5_rrf
```

`--dev-run`은 `train_gold/top_indices.npy`, `train_gold/query_ids.json`, `catalog_ids.json`이 있는
BM25 형식 순위 run만 받는다. Contriever validation 순위는 이 형식이 아니므로 비용은 별도로 측정해야 한다.

## 6. 결과: BM25 기준 (`runs/review_memory_bm25_20261117`)

| 항목 | 값 |
|---|---:|
| dev R@10 (전 → 후, 비용만 측정) | 0.39675 → 0.38550 (−1.125%p) |
| dev 수정 행 비율 | 84.8% |
| test 수정 행 비율 | 77.3% |
| test 예상 비용 (수정 행당 dev 비용 기준) | 약 −1.0%p |
| Kaggle | 미제출 |

같은 추정 방식으로는 BM25 기준 Kaggle에서 +6~9%p 정도의 순증을 예상한다(0.42149 기준). 측정값이 아니다.
BM25는 기존 top-10에 정답이 없는 경우가 많아, E5 기준보다 새로 맞힐 여지가 크다.

## 7. 한계와 다음 단계

- dev로는 이득을 측정할 수 없다. 비용은 dev, 이득은 Kaggle 확인으로만 본다.
- 10위 교체는 근거가 약한 행에서도 약 1%p 비용을 낸다. 다음 단계는 기준 순위가 깊은 목록(Contriever Top-300,
  BM25 Top-100)일 때 X의 기준 순위를 함께 보는 결합이다. 구간별 이득은 위 3절의 dev 대 test 초과분으로 라벨 없이 추정할 수 있다.
- 같은 상품을 찾는 dense 매칭이 필요하면 허용 모델(Contriever) 쿼리 임베딩을 쓴다. E5 임베딩은 쓰지 않는다.
- GNN으로 학습하려면 학습 쿼리 리뷰를 나눠 같은 상품 쌍을 만드는 시뮬레이션이 필요하다(5 대 5 비교와 분포가 다름).
