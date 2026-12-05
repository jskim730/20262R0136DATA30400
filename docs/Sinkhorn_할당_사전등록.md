# Sinkhorn 할당 후처리 사전등록 (2026-12-04)

이 문서는 출력 CSV와 진단값을 만들기 **전에** 고정한다. 결과가 나온 뒤 아래 설정과 판정 기준을 바꾸지 않는다.

## 1. 배경

R2_FULL Top-500, F → column norm(K10 순서, `T_F = 1.3741944196909293`)의 Kaggle 점수(user-reported):

| strength | 2 | 2.5 | 3 | 3.5 |
|---|---|---|---|---|
| Top-500 | 0.85386 | 0.85607 | 0.85768 | 0.85648 |

- strength 2는 사전에 정한 규칙의 값이고, 3은 public LB를 보고 고른 값이다.
- 후보가 깊어질수록 더 강한 column 벌점이 유리했다(Top-200 최적 ≥ 2.5, Top-500 최적 ≈ 3).
- 테스트 gold는 테스트 쿼리 사이에서 서로 겹치지 않는다(column norm probe). 즉 한 상품은 최대 한 쿼리의 정답이다.
- column norm은 사실상 상품별 offset이다(D_new 분석: 상품 offset만으로 Top-10이 9.97/10 일치).

column norm은 이 "상품당 최대 1개" 제약을 한 번의 벌점으로 근사하고 strength로 세기를 맞춘다. Sinkhorn 할당은 같은 제약을 수렴할 때까지 반영하는 방법이다. strength 손잡이가 사라진다.

## 2. 방법 (고정)

입력은 K10 depth export(`runs/r2full_k10_depths_20261204`)와 같은 것을 쓴다. R2_FULL Top-500 test 로짓과 후보, 고정 logistic F(`runs/r2full_k10_fusion_calibration_20261203/r2full_dev.json`의 deployment)를 그대로 쓴다.

1. `E_qi = exp(F_qi / T_F)`. 쿼리 q의 Top-500 후보 i에만 정의한다. `T_F`는 위의 dev sigma 규칙 값으로 고정한다.
2. 수송 계획 `P_qi = u_q · E_qi · v_i`에 다음 제약을 건다.
   - 행: `Σ_i P_qi = 1`. 쿼리마다 정답이 하나다.
   - 열: `Σ_q P_qi ≤ 1`. 상품마다 정답 쿼리가 최대 하나다.
3. 쌍대 좌표 상승(capacitated Sinkhorn)으로 푼다.
   - `u_q = 1 / Σ_i E_qi v_i`
   - `v_i = min(1, 1 / Σ_q u_q E_qi)`
   - 초기값은 `v = 1`이다. 이 갱신은 KL 정규화 수송 문제의 쌍대를 블록별로 정확히 최대화한다.
4. 수렴 기준: `max_i |log v_i^(t) − log v_i^(t−1)| < 1e-6`. 최대 5,000회 반복하고, 그때까지 수렴하지 않으면 실패로 기록하고 제출하지 않는다.
5. 순위: `F_qi / T_F + log v_i` 내림차순으로 Top-10을 만든다. 동점은 기존 후보 순서(stable)로 정한다. 쿼리 안에서 `u_q`는 순위에 영향이 없다.

자기 표 제거(own-vote removal)는 하지 않는다. 열 제약이 그 쿼리 자신을 포함한 합이기 때문이다. strength와 온도 배수는 없다.

설정은 [configs/sinkhorn_assignment.json](../configs/sinkhorn_assignment.json), 구현은 [src/review_matching/sinkhorn_assignment.py](../src/review_matching/sinkhorn_assignment.py)에 있다.

## 3. Kaggle 제출과 판정 (1회)

제출 파일은 `runs/<run-id>/r2full_top500_sinkhorn.csv` 하나다. 비교 대상과 판정은 다음과 같다.

| 결과 | 판정 |
|---|---|
| ≥ **0.85586** (strength 2 Top-500 0.85386 + 0.20pp) | **통과.** 규칙 기반 최종 후보를 strength 2에서 Sinkhorn으로 교체한다. |
| ≥ 0.85768 (strength 3, LB 선택값)이면서 통과 | 위에 더해, LB 선택 없이 최고점을 낸 단일 최종 후보로 삼는다. |
| 0.85386 이상, 0.85586 미만 | 잡음 범위. 보고서 ablation으로만 기록하고, 규칙 기반 최종 후보는 strength 2로 유지한다. |
| < 0.85386 | 기각. |

금지 사항:
- 결과를 본 뒤 `T_F`, 수렴 기준, 용량(1), 깊이를 바꿔 다시 제출하지 않는다.
- Sinkhorn과 strength 벌점을 섞은 변형도 제출하지 않는다.
- Top-200/300/400 Sinkhorn은 만들 수 있다. 다만 보고서 표의 칸을 채우는 용도로만 쓰고, 최종 선택에는 쓰지 않는다.

## 4. 제출 전에 기록할 라벨 없는 진단

판정 기준이 아니고 해석용이다. 출력 run의 `summary.json`에 남긴다.

- 반복 횟수, 최종 `max |Δ log v|`, 수렴 후 최대 열 합과 최소 행 합의 오차.
- `v < 1`인 상품 수와 `log v` 분위수.
- top-1 중복 초과량(`쿼리 수 − 서로 다른 top-1 수`): Sinkhorn과 strength 2·3 Top-500 비교.
- strength 2·3 Top-500 대비 top-1과 Top-10이 바뀐 쿼리 수.
- Spearman 상관: 상품 offset `log v_i`와 strength 벌점 `−log1p(mass_i)`(own vote 포함). 두 방법이 같은 상품을 누르는지 본다.

provenance 확인: 같은 실행에서 strength 2 Top-500 CSV를 다시 만든다. 기존 해시 `7c9a607d…1e43`와 일치하지 않으면 중단한다.

### 4.1 실행 결과 (제출 전 기록, 2026-12-04)

- run: `runs/sinkhorn_r2full_top500_20261204`
- 기준 CSV 재현: strength 2·3 Top-500과 strength 2 Top-200의 해시가 모두 일치했다.
- 주 제출: `r2full_top500_sinkhorn.csv`, SHA-256 `64b86346…dbb`

| | Sinkhorn Top-500 | strength 2 | strength 3 |
|---|---|---|---|
| top-1 중복 초과량 | **3,790** | 2,665 | 2,046 |
| Sinkhorn 대비 top-1이 바뀐 쿼리 | – | 2,206 | 3,530 |
| Sinkhorn 대비 Top-10 집합이 바뀐 쿼리 | – | 16,694 | 18,655 |

- 수렴: 495회 반복. 최대 열 질량 1.000001, 상보 여유 위반 1e-6.
- 벌점을 받은 상품: 50,000개 중 3,544개(7%). `log v` 최솟값 −2.47, 1% 분위수 −0.73.
- Spearman(`log v`, `−log1p(mass)`) = 0.44.
- Top-200(보고용): 중복 초과량 3,721, 벌점 상품 3,781개.

해석은 판정 기준이 아니고 참고용이다. 열 질량이 1을 넘는 상품만 벌점을 받기 때문에, Sinkhorn은 strength 2보다 **약한** 보정이다. top-1 중복도 덜 줄었다. 반면 column norm은 질량이 1보다 작은 상품까지 모두 누른다. 쿼리 19,858개에 상품 50,000개라 정답 쿼리를 하나라도 가진 상품은 약 40%뿐이다. 그래서 "질량이 1보다 작아도 이미 다른 쿼리가 가져갔을 가능성"이라는 사전확률 효과가 column norm에는 들어 있고, 용량 1 제약에는 들어 있지 않다. 이 관찰을 근거로 용량이나 온도를 바꾼 변형을 같은 사전등록 아래에서 내지 않는다(§3).

## 5. dev를 쓰지 않는 이유

dev probe의 은행은 쿼리 2,000개뿐이다. 그래서 열 방향 질량이 희박하고, K10 때도 dev로는 판정할 수 없었다(+1/−2). R2_FULL은 dev가 학습에 들어가 in-sample이기도 하다. 그래서 판정은 Kaggle 1회 제출로만 하고, 구현 정확성은 단위 테스트(작은 행렬에서 제약 만족, 충돌이 없으면 순위 불변, hub 상품 벌점)로 확인한다.

## 6. 보고서 기록

결과는 `reports/experiments.csv`와 `reports/dnew_r2full_kaggle_20261204.json`(또는 별도 report JSON)에 기록한다. 보고서에는 Sinkhorn을 column norm의 transductive 확장으로 적는다. 테스트 쿼리 전체를 함께 보는 후처리라는 뜻이다.

## 7. 결과와 판정 (2026-12-04)

Kaggle Recall@10(user-reported): **0.83986**. 기록은 `reports/sinkhorn_r2full_kaggle_20261204.json`과 `reports/experiments.csv`에 있다.

- strength 2 Top-500(0.85386) 대비 **−1.40pp**, strength 3(0.85768) 대비 −1.78pp다. 0.85386보다 낮으므로 **기각**한다. 규칙 기반 최종 후보는 strength 2 Top-500으로 유지한다.
- 이 점수는 column norm을 쓰지 않은 R2_FULL Top-200 F(0.83110)와 strength 2 사이에 있다. 제출 전 진단(top-1 중복 초과량 3,790, 벌점 상품 7%)이 예고한 대로 "약한 보정"이었다.
- 보고서용 해석: column norm의 효과는 "상품당 정답 최대 1개"라는 용량 제약을 강제하는 데서 오지 않는다. 대부분은 다른 쿼리가 질량을 많이 준 상품을, 용량에 못 미치더라도 낮추는 사전확률 효과에서 온다. Top-500에서 strength를 3까지 올릴수록 좋아진 것도 같은 방향이다. 용량 제약만 정확히 풀면 그 효과의 상당 부분을 잃는다.
- 사전등록(§3)에 따라 용량·온도를 바꾼 Sinkhorn 변형은 내지 않는다. Top-200 Sinkhorn CSV(`caa74888…35cf`)는 제출하지 않았다.
