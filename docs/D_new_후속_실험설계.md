# D_new 이후 실험 설계: column norm을 학습으로 옮기기

> 개발 당시 기록이다. 본문의 명령과 `src/`·`scripts/` 경로는 정리 전 구조(commit `5d73d4f`) 기준이며, 현재 실행 방법은 [최종 제출 재현 안내](R2_FULL_재현.md)를 따른다.

2026-11-28 작성 · 구현 전 설계 · Codex 검토용

이 문서는 사용자와 Claude가 논의한 결과를 정리했다. 같은 질문에 대한 두 개의 답변(제안 A·B)을 비교하고, 로컬 산출물로 핵심 주장을 다시 계산했다. 아래 수치는 별도 표시가 없으면 이번에 로컬에서 재계산한 값이다. Kaggle 점수는 모두 사용자 보고값이다. 기존 설계는 [문서 확장 CE 실험 설계](문서확장_CE_실험_설계.md)와 [실행 문서](ModernBERT_문서확장_실행.md)에 있다.

## 0. Codex 작업 지시

1. **먼저 피드백.** 이 문서 전체를 읽고, 구현 전에 11절의 질문과 그 밖에 동의하지 않는 부분에 의견을 남긴다. 2절의 재계산 수치는 부록 A의 방법으로 직접 재현해 확인한다.
2. **구현 순서.** 사용자가 피드백을 승인하면 Step 0(5절)부터 구현한다. 한 Step의 통과 조건을 확인한 뒤 다음 Step으로 넘어간다.
3. **지킬 규칙**(`AGENTS.md`)
   - push 등 원격 반영은 하지 않는다.
   - `data/raw/`와 `reference/` 원본을 보존하고 `data/source_manifest.json`으로 검증한다.
   - 리뷰 본문, 요약, 재작성 결과를 출력하거나 외부 LLM에 보내지 않는다. 로그에는 집계값만 남긴다.
   - 공통 구현은 `src/review_matching/`에 둔다. 경로는 프로젝트 루트 기준으로 해석한다.
   - 서버(TITAN aikusrv03·aikusrv04) 업로드·실행과 AWS 학습은 사용자가 승인한 뒤에 한다.
4. **보고.** 각 Step의 산출물 경로, SHA-256, 통과 조건 결과를 남긴다. 실제 Kaggle 제출 결과는 사용자 보고를 받은 뒤에만 `reports/`와 `reports/experiments.csv`에 기록한다.

## 1. 현재 위치

| 시스템 | 후보 | Kaggle R@10 | 기록 |
|---|---|---:|---|
| ModernBERT epoch 2, 순수 CE | 기존 RRF Top-200 | 0.71185 | [기록](../reports/modernbert_epoch2_kaggle_20261124.json) |
| 위 + column norm | 같음 | 0.74347 | [기록](../reports/modernbert_epoch2_postprocess_kaggle_20261126.json) |
| epoch 2 + F(`ce_text_time`, 학습 리뷰 IDF), column norm 없음 / 있음 | 같음 | 0.77449 / 0.79897 | [기록](../reports/overlap_submission_kaggle_20261127.json) |
| **D_new epoch 3, 순수 CE** | Stage 2 RRF Top-200 | **0.78759** | JSON의 `same_checkpoint_raw.kaggle_recall_at_10`이 아직 `null`이고 `experiments.csv`에 행이 없다. Step 0에서 채운다 |
| **D_new epoch 3 + column norm** (T=0.8879816680611835, strength 2) | 같음 | **0.81710** | [기록](../reports/dnew_stage2_rrf_e3_kaggle_20261128.json) |

- 아직 하지 않은 것: **D_new + F**. 기존 설계의 사전 등록 비교 1~3에 해당한다. 현재 `submit`은 `--stage2-test-run`을 받지 않는다([document_expansion.py:399](../src/review_matching/document_expansion.py:399)).
- 로컬에 없는 것: TITAN aikusrv03의 Stage 2 dev 평가 산출물. `runs/docexp_s2rrf_selection`, `docexp_s2rrf_d_fit_e2`·`_e3`, `docexp_s2rrf_d_assess`, `docexp_s2rrf_d_five`, `docexp_s2rrf_b0_five`, `docexp_s2rrf_probe_b0`, `docexp_s2rrf_assessment`이다(`scripts/docexp_stage2_titan.sh`의 기본 이름). column norm temperature의 출처는 `docexp_s2rrf_assessment/summary.json`(SHA-256 `f7624b17…dde81`)이다.
- column norm은 D_new에서 +2.95%p, epoch 2에서 +3.16%p였다. D_new는 column norm 효과를 흡수하지 못했다.

**목표.** column norm을 제출 CSV에 붙이는 후처리는 최후 수단으로 둔다. 그 효과를 학습된 모델 안으로 옮기고, 최종 추론은 질의 하나씩 하는 CE(+F)로 끝내는 것이 목표다. 테스트 질의는 교수님이 허용한 반지도 학습(SSL)에만 쓴다.

## 2. 확인된 사실

### 2.1 column norm은 사실상 상품별 고정 감점이다

[구현](../src/review_matching/submission_postprocess.py:152)은 질의 q의 후보 점수를 `s/T`로 나눈 softmax 가중치 `w_q(d)`로 바꾼다. 모든 test 질의에서 상품 d가 받은 질량을 `M_d = Σ_q w_q(d)`라 하면, 점수는 `s/T − 2·log1p(M_d − w_q(d))`가 된다.

- 자기 표 `w_q(d)`를 빼지 않은 순수 상품별 감점 `s/T − 2·log1p(M_d)`로 바꿔도, Top-10이 평균 **9.973/10** 같다.
- column norm이 raw 대비 바꾸는 상품은 질의당 2.057개, 순수 상품별 감점은 2.076개다.
- 질의마다 다른 부분(자기 표 제거)이 순위에 주는 영향은 질의당 약 0.03개다.
- **결론:** column norm의 효과는 "여러 test 질의에서 반복해서 높은 점수를 받는 상품을 깎는 상품별 오프셋"이다. 질의끼리의 개별 경쟁은 거의 기여하지 않는다.

### 2.2 D_new test 점수의 집중도(라벨 없음)

| 지표 | raw | column norm |
|---|---:|---:|
| 서로 다른 1위 상품 수 | 14,748 | 17,152 |
| 1위 중복 초과 수(Σ(빈도−1)), 정답이 1:1이므로 최소 오답 수 | **5,110** | **2,706** |
| 1위 상품의 최대 빈도 | 12 | 5 |
| 20개 이상 질의의 Top-10에 든 상품이 차지하는 Top-10 칸 비율 | 6.7% | 0.0% |
| 1위가 라벨 상품(train+dev 2만 개)인 비율 | 65.5% | 62.2% |

- 후보 전체에서 라벨 상품의 비율은 39.2%, epoch 2의 1위에서는 41.8%였다.
- 65.5%는 겹침이 45% 안팎이고 D_new가 짝을 잘 찾으면 나올 수 있는 값이다. 첨부 편향의 근거로는 약하다.
- top-1 변경 4,703개, Top-10 구성 변경 18,467개, 질의당 평균 교체 2.057개는 [기존 요약](../runs/dnew_stage2_rrf_kaggle_e3_column_norm_20261128/summary.json)과 일치한다.

### 2.3 확신 의사 라벨에는 column norm 정보가 거의 없다

상호 최선(mutual best)의 정의는 다음과 같다. column norm 후 질의 q의 1위 상품을 d라 할 때, d를 후보로 가진 test 질의 중 raw logit이 가장 높은 질의가 q이면 상호 최선이다. 이 쌍은 자동으로 1:1이다.

| column norm 1·2위 차이 ≥ | 상호 최선 질의 | 비율 | 라벨 상품 비율 | 그중 column norm이 1위를 바꾼 수 |
|---:|---:|---:|---:|---:|
| 0 | 8,525 | 42.9% | 63.9% | 1,068 |
| 0.5 | 6,619 | 33.3% | 66.5% | 249 |
| 1 | 5,190 | 26.1% | 66.8% | 56 |
| 2 | 3,216 | 16.2% | 66.1% | 0 |

column norm의 이득은 거의 모든 질의의 Top-10 경계에서 생긴다. 반면 확신 hard 라벨은 raw CE가 이미 맞히는 1위를 반복할 뿐이다. column norm을 가중치로 옮기려면 hard 라벨이 아니라 **교사 분포 전체의 soft 증류**가 필요하다.

### 2.4 학습 질의 은행 보정(제안 B의 1번)은 대부분 dev 착시다

ModernBERT epoch 2를 사용했다. 학습 질의 18,000개의 in-sample logit(정답 강제 삽입)으로 상품별 질량을 만들고, 5-review dev 1,000개를 질의마다 독립적으로 재정렬했다(T=1, strength 2). 제안 B의 0.694 / 0.725 / 0.717은 그대로 재현된다. 보정값을 "18k 학습 상품인지"의 집단 평균과 그 안의 차이로 나누면 다음과 같다.

| 보정 | dev R@10 | 회복 / 손실 |
|---|---:|---:|
| raw | 0.694 | — |
| 학습 은행 전체 질량(학습 정답 포함) | 0.725 | 40 / 9 |
| └ 집단 평균만 | 0.720 | 26 / 0 |
| └ 집단 내 잔차만 | 0.702 | 24 / 16 |
| 학습 은행 오답 질량만 | 0.717 | 34 / 11 |
| └ 집단 평균만 | 0.707 | 13 / 0 |
| └ 집단 내 잔차만 | 0.701 | 26 / 19 |
| 참고: dev 1,000개 은행 column norm | 0.697 | 3 / 0 |

- dev 정답은 학습 상품인 적이 없다. 그래서 학습 상품을 집단으로 깎기만 해도 dev 점수가 오른다. 집단 효과를 빼면 +0.7%p이고 26/19로 잡음 수준이다.
- 집단 차이를 같은 단위(후보 쌍 평균 `log1p` 질량)로 비교했다. 학습 은행(오답만, dev 후보)은 학습 상품 0.386 대 그 외 0.287로 **+0.099**다. epoch 2 test 은행의 실제 penalty(자기 표 제거)는 0.381 대 0.362로 **+0.019**다. 학습 은행은 test 은행보다 학습 상품을 약 5배 강하게 깎는다. D_new test 은행은 0.386 대 0.305(**+0.081**)이고, D_new 학습 은행의 차이는 아직 모른다.
- epoch 2 test에서 학습 은행 보정은 column norm이 새로 들여오는 상품의 43~45%만 재현한다. 상품별 질량의 Spearman 상관은 0.32다. 학습 은행은 test 은행의 대체물로서 절반 정도의 정보만 갖는다.
- 0.725는 학습 정답이 자기 상품에 준 질량까지 포함한다. 학습 상품을 일괄 감점하는 효과가 섞여 있어 쓰지 않는다.

### 2.5 열 방향 손실은 상품별 오프셋을 배울 수 없다

제안 B의 2번은 같은 상품 d에 대해 정답 질의 q⁺와 혼동 질의 q⁻들을 묶는 softmax `L = −log softmax_{q∈G} s(q,d)[q⁺]`다. 이 손실은 d의 점수 전체에 같은 값 δ_d를 더해도 변하지 않는다. 그래서 δ_d 방향의 기울기는 0이다(`Σ softmax − 1 = 0`). 2.1절에 따르면 column norm은 바로 이 상품별 오프셋이다. 따라서 열 방향 손실로는 column norm의 주성분이 직접 학습되지 않는다.

- 열 방향 손실이 배울 수 있는 것은 질의마다 다른 상호작용과 질의 쪽 오프셋뿐이다. 질의 쪽 오프셋은 행 단위 순위에 영향을 주지 않는다.
- 상품별 오프셋은 **행 방향 손실**만 학습시킨다. 쏠림 상품을 hard negative로 자주 보여 주거나, column norm 교사의 행 분포를 증류하는 방법이다.
- 추가로 열 방향 손실은 정답 질의가 있는 18k 학습 상품에만 걸린다. 카탈로그의 60%인 비라벨 상품에는 신호가 가지 않는다.

### 2.6 교사 후보를 줄였을 때 column norm의 안정성

D_new raw 순서로 Top-K만 남기고 column norm을 다시 계산하면, 원래 Top-200 결과와의 Top-10 교집합은 다음과 같다.

- K=100: 평균 9.897/10, 집합이 완전히 같은 질의 89.8%
- K=50: 평균 9.664/10, 집합이 완전히 같은 질의 68.6%

test 재채점을 교사 Top-100으로 줄이는 cascade는 허용 가능하다. 다만 비교 기준도 같은 깊이로 맞춘다(8.3절).

## 3. 두 제안의 검토와 결정

제안 A는 Claude의 첫 답변이고, 제안 B는 사용자가 가져온 다른 답변이다.

| 항목 | 출처 | 판정 | 근거 |
|---|---|---|---|
| D_new + F(± column norm)를 먼저 측정 | A·B 공통 | **수용, Step 0** | CPU만 필요하다. 사전 등록 비교 1~3의 미완료분이다 |
| epoch 2 학습 은행 점수표를 D_new에 적용(C/D) | B | **기각** | 2.4절. 이득 대부분이 학습 상품 집단 효과다. 모델이 다르고 척도도 다르다 |
| D_new용 학습 은행 보정 | B | **부산물로만 확인** | Step 1의 train 채점에서 공짜로 나온다. 집단 평균을 제거한 잔차만 평가한다 |
| 3팔 추가 학습(대조군, 업데이트·쌍 수 일치) | B | **수용** | 이전 이어 학습(+0.7%p 유의하지 않음, −2.0%p) 때문에 "더 학습한 효과" 대조가 필요하다 |
| 2번 팔: D_new 재마이닝 hard negative | B | **수용(R2)** | 행 방향이라 쏠림 상품의 오프셋을 학습할 수 있다 |
| 3번 팔: 열 방향 손실 | B | **선택 팔로 강등(R4)** | 2.5절 |
| test 질의 soft 증류(SSL) | A | **주 실험 팔(R3)** | 2.1·2.3절. column norm의 상품별 오프셋을 행 방향으로 직접 가르친다. 학습에 없던 "리뷰 5개 질의 + 첨부" 조건도 함께 학습한다 |
| hard 의사 라벨(상호 최선) | A | **보류** | 2.3절. 정보량이 적다. R3 이후 별도 실험으로 둔다 |
| Top-300 후보 확장 | B | **dev 진단만** | 제안 B의 dev 수치(300에서 1,936개, 500에서 1,961개)는 로컬 `rrf_rows.npz`가 깊이 200이라 확인하지 못했다. 최대 +1.55%p이고 test 비용은 약 8시간이다 |
| 학습 리뷰 검색으로 후보 추가 | A·B 공통 | 보류 | Top-300 진단 결과를 본 뒤 결정한다 |
| D_new + B0 앙상블 | A | 보류 | dev 5-review의 B0·D_new 점수가 같은 후보 위에 있어 CPU로 먼저 볼 수 있다. 우선순위는 낮다 |
| GNN | A·B 공통 | 보류 | 2.1절에서 질의 간 개별 신호가 거의 없다. 더 강한 결합(dual softmax, capped Sinkhorn)은 이전에 더 나빴다. test 밀도와 맞는 라벨 은행도 없다 |

## 4. 실험 순서 한눈에 보기

| Step | 내용 | 위치 | 예상 시간 | 다음으로 넘어가는 조건 |
|---|---|---|---|---|
| 0 | D_new + F 제출 경로, raw 기록 | 로컬 CPU (+ TITAN 산출물 복사) | 수 시간 | raw·column norm CSV의 SHA-256 재현 |
| 1 | D_new로 학습 질의 Top-50 채점(첨부 없음) | aikusrv04 6장 | 약 2시간 | 완료·유한값·순서 검증 |
| 2 | R1·R2·R3(+선택 R4) 이어 학습 | AWS L4 BF16 | 팔당 약 2.2~2.5시간 | smoke 통과, 팔별 영수증 |
| 3 | dev 평가, test 채점, Kaggle | TITAN FP32 / 로컬 | dev 팔당 약 2.2시간, test 팔당 약 8시간 | 8절 판정 |
| 4 | dev Top-300 진단(병행) | TITAN | 약 0.5~1시간 | 9절 기준 |

처리량 근거: D_new test 7,086,626쌍은 aikusrv04 TITAN Xp 6장에서 58,132초(초당 122쌍)가 걸렸다. dev fit 절반 209,229쌍은 1,284초였다. D_new 학습은 L4에서 epoch당 약 7,900초였다.

## 5. Step 0: D_new + F 제출 경로

**준비.** TITAN에서 1절의 Stage 2 dev 산출물 7개를 로컬 `runs/`로 복사한다. `summary.json`의 SHA-256 체인을 검증한다. 서버 접근은 사용자 승인 후에 한다.

**코드 변경**
- `submit` 모드가 `--stage2-test-run`을 받도록 인자 검사를 바꾼다([document_expansion.py:399](../src/review_matching/document_expansion.py:399)).
- `cohort(..., "test")`는 이미 `stage2_test_cohort`를 지원한다.
- `evaluate`의 `submit` 분기가 Stage 2 selection·assessment의 `stage2_rrf` 정책 일치를 확인하게 한다. 지금은 `assess`에만 있다.

**산출물.** 기존 [`submissions()`](../src/review_matching/document_expansion_evaluation.py:358)로 `raw.csv`, `raw_fusion.csv`, `column_norm.csv`, `column_norm_fusion.csv`를 만든다.

**통과 조건(재현 게이트)**
- `raw.csv` SHA-256이 `da2671dde42d6bf610399e837abac7cf2568628bbae1868a745edc0c6c172eea`와 같다.
- `column_norm.csv`가 `d58c06c7421f45dea9cd733b250592e38827f15b0b5b83a7facc1776eb469b21`과 같다.
- dev에서 계산한 temperature가 0.8879816680611835와 같다.
- 어긋나면 원인을 기록하고 멈춘다.

**F의 단위.** F의 CE 특징은 dev 적합부터 `logit/T` 단위로 정의한다(기존 설계 7절). F는 dev에서 column norm 없이 적합되고 test에서는 column norm 이후 값에 적용된다. 이 불일치는 기존 0.79897과 같은 구조이므로 이번에는 기록만 한다.

**기록.** `reports/dnew_stage2_rrf_e3_kaggle_20261128.json`의 raw 점수(0.78759, user-reported)와 `experiments.csv`의 raw 행을 추가한다.

**Kaggle(사전 등록)**
- K1: `raw_fusion.csv` 대 0.78759
- K2: `column_norm_fusion.csv` 대 0.81710

**함께 볼 dev 값.** `docexp_s2rrf_assessment`의 45% `D_new_vs_D_new_pure`, 5-review `D_new_vs_B0`, 첨부 오답의 Top-10 진입률을 본다. 같은 dev 점수로 D_new + B0 앙상블(z-score 평균, 가중치 1개는 fit 절반에서 선택)도 CPU로 한 번 계산한다. 앙상블은 신뢰구간 하한이 0을 넘을 때만 후속 후보로 올린다.

## 6. Step 1: D_new로 학습 질의 in-sample 채점

**새 기능.** `score --kind train`.
- 대상: 18,000 학습 질의, 리뷰 5개(원래 순서)
- 후보: 자기 정답 + mining 캐시 앞 50개 = 51열
- 모든 후보를 첨부 없이 채점한다. 학습의 k=5 그룹 조건과 같다.
- FP32로 채점하고, 출력 `scores.npz`에 `rows[18000,51]`, `scores`를 담는다.
- 기존 shard·resume·영수증 체계를 따른다.

**용도**
1. R2·R3의 hard negative: 정답을 제외하고 D_new 점수로 다시 정렬한 Top-10 오답
2. 부산물: D_new 학습 은행 보정
   - 오답 질량만 쓰고, 18k 학습 상품 집단과 그 외 집단의 평균을 각각 뺀 잔차만 쓴다. Top-50 근사다.
   - 5-review dev(`docexp_s2rrf_d_five`)에서 한 번 평가한다.
   - D_new 학습 은행의 집단 차이와 D_new test 은행의 +0.081도 함께 보고한다.
   - 잔차의 dev 이득 신뢰구간이 0을 넘을 때만 Kaggle 비교 후보에 올린다.
3. 진단: D_new in-sample R@10, 질의당 Top-10 오답 수

**규모.** 918,000쌍, 약 2시간.

## 7. Step 2: 이어 학습 세 팔

**공통 조건**

| 항목 | 값 |
|---|---|
| 초기화 | D_new epoch 3 (`runs/docexp_d_new/epoch_03.pt`, SHA-256 `605bfa4f…fc3bd6`). 체크포인트는 AWS·TITAN 작업 경로에만 있고 로컬에는 없다. 로컬에는 `runs/dnew_stage2_rrf_kaggle_e3/aikusrv04_run_archive.tar.gz` 안에 학습 영수증만 있다 |
| 학습량 | 18,000 그룹 슬롯 × 1 epoch(그룹당 8쌍, 144,000쌍) |
| 최적화 | AdamW, LR 5e-6, weight decay 0.01, warmup 5%, linear decay, effective batch 16질의 |
| 입력 | max_length 2048, D_new와 같은 pair encoder·날짜·k 분포(0.1875, 0.375, 0.1875, 0.25)·m/7 첨부 규칙 |
| 난수 | sampling epoch offset 3(D_new가 쓴 1~3 다음 추첨), seed 42 |
| 정밀도 | BF16 학습(L4), FP32 채점(TITAN) |

이어 학습의 부모 검증은 기존 `training_run`의 spec 비교와 충돌할 수 있다. 부모가 2048 길이의 D_new이기 때문이다. 부모 영수증(`execution.json`, `summary.json`)과 체크포인트 SHA로 검증하는 새 경로를 만든다. 기존 호환성 검사는 유지한다.

**팔 구성**

| 팔 | 학습 그룹 | 답하는 질문 |
|---|---|---|
| R1 | 기존 손실·샘플러 그대로 | 단순히 더 학습한 효과 |
| R2 | 음성 구간 [1~10위: 3개]를 Step 1의 D_new Top-10 오답에서 균등하게 3개 뽑아 교체. [11~30: 2], [31~100: 1], [101~200: 1]은 기존 RRF 캐시 그대로. 중복이면 같은 구간에서 대체 | D_new 재마이닝 효과. 쏠림 상품이 행 방향 음성으로 자주 등장한다 |
| R3 | R2와 같은 학습 그룹 13,500개 + test 그룹 4,500개(25%, epoch마다 seed로 무작위 선택) | column norm 교사의 soft 증류. R3−R2가 SSL의 순효과다 |
| R4(선택) | R2 + 열 방향 그룹 25%(학습 그룹 13,500개) | 열 방향 손실의 순효과. 2.5절에 따라 R2와 비슷할 것으로 예측한다 |

**R3 test 그룹 계약**
- **교사 점수:** `runs/dnew_stage2_rrf_test_e3/scores.npz`(SHA-256 `005dc2ed…5a452`)에 Step 0과 같은 column norm을 적용한 점수 `c = s/T − 2·penalty`(T=0.8879816680611835).
- **후보 8개:** 교사 `c` 순위 1위 + 2~200위에서 구간별 추첨(2~10위 3개, 11~30위 2개, 31~100위 1개, 101~200위 1개). 위치는 셔플한다.
- **질의:** test 질의의 리뷰 5개(원래 순서). D_new처럼 날짜 접두어를 붙인다.
- **첨부**
  - 후보가 **18k 학습 split 상품(`retrieval.train`)이면** `review_bundles`의 묶음 3개 중 하나(질의·상품별 seed)를 붙인다.
  - **dev 상품(2k)에는 붙이지 않는다.** 붙이면 dev 리뷰가 학습에 들어가 dev 평가가 오염된다. test 채점에서는 dev 상품에도 첨부되므로 작은 분포 차이가 남는다. 이를 기록한다.
  - 그 밖의 상품은 첨부 없이 둔다.
- **손실:** `KL(p ‖ q)`
  - `p = softmax(c[8개])`, `q = softmax(s_student[8개] / T)`
  - test 그룹 가중치 λ=1, 그룹 평균
  - 학습 그룹 손실은 기존 cross entropy 그대로다.
- **알려진 차이:** 교사 점수는 묶음 3개의 평균이고 학생은 묶음 하나를 본다. 수용한다.
- **경계 검사**
  - test 질의 리뷰가 참조로 쓰이지 않는다.
  - dev 상품 리뷰가 어떤 그룹에도 첨부되지 않는다.
  - test 질의의 정답 라벨은 존재하지 않는다(읽지 않는다).
- **기록:** 교사 점수 SHA, T, 선택된 test 질의 목록, 그룹별 첨부 수와 길이.

**R4 열 방향 그룹(선택)**
- 상품 d는 18k 학습 상품이다. 정답 질의 q⁺는 d의 학습 질의다.
- 혼동 질의 7개는 Step 1에서 d를 Top-10에 잘못 올린 학습 질의다. 부족하면 RRF 캐시 역색인으로 채운다.
- 모든 질의의 k를 같게 맞추고, d는 **첨부 없이** 둔다. d의 참조는 q⁺ 자신의 리뷰라 짝 일치가 지름길이 되기 때문이다.
- 손실은 질의 8개에 대한 softmax cross entropy다.

## 8. Step 3: 평가와 판정

### 8.1 dev(의사 라벨 없음)

- 팔마다 Stage 2 후보에서 3-review fit·assessment probe와 5-review dev를 채점한다. F는 팔마다 따로 적합한다.
- 비교: R1 대 D_new e3, R2 대 R1, R3 대 R2, (R4 대 R2).
- 판정 기준은 기존 설계 5절을 그대로 쓴다.
  - 45% 전체 R@10 차이의 paired bootstrap 95% 하한 > 0
  - 짝 없는 층 차이의 하한 ≥ −0.010
  - 5-review 진단 병행
- R3의 목표 효과(test 은행의 쏠림 흡수)는 dev에서 측정되지 않는다. epoch 2 기준으로 dev 1,000개 은행 column norm은 +0.3%p에 그쳤다. 같은 방법이 Kaggle에서는 +3.16%p였다. 그래서 R3의 dev 판정은 **비열등성만** 본다.

### 8.2 test 라벨 없는 흡수 지표(채점 직후, Kaggle 전에 기록)

| 지표 | D_new e3 기준값 | 흡수되면 |
|---|---:|---|
| raw 1위 중복 초과 수 | 5,110 | 감소 |
| raw에 column norm을 다시 적용할 때 질의당 바뀌는 Top-10 상품 수(같은 T 규칙) | 2.057 | 감소 |
| raw 1위가 라벨 상품인 비율 | 65.5% | 기록만 |

학생 모델의 T는 기존 `temperature_for` 규칙(dev fit 절반, 첨부 불가 후보의 상위 30개 logit 표준편차 비율)으로 다시 구한다. Kaggle 결과를 보고 T를 바꾸지 않는다.

### 8.3 test 채점

- R3은 dev 비열등이면 항상 채점한다. R2는 dev에서 R1을 이겼을 때만, R1·R4는 dev 결과가 가장 좋을 때만 채점한다.
- 후보는 D_new e3 raw 순서의 Top-100이다(cascade, 약 350만 쌍, 약 8시간).
- 같은 깊이의 비교 기준으로 **D_new e3의 column norm@100**을 로컬에서 만든다. Top-200 결과와 Top-10 교집합 9.897/10이다.
- 최종 후보 하나는 예산이 되면 Top-200 전체로 다시 채점한다.

### 8.4 Kaggle(사전 등록)

| # | 제출 | 기준 | 해석 |
|---|---|---|---|
| K3 | 선택된 학생 모델 단독 | 0.78759 | 흡수율 = (K3 − 0.78759) / (0.81710 − 0.78759) |
| K4 | 학생 + (K1/K2에서 F가 도움이 됐으면 F) + column norm | max(0.81710, K2) | 실제 성능 상승 여부 |

- R3의 흡수는 상당 부분 column norm을 모델 안으로 **옮겨 담는 것**이다. 흡수율만으로 성능이 올랐다고 보고하지 않는다. 실제 상승은 K4가 기준보다 높을 때만 인정한다. 공개 점수 차이가 0.5%p 미만이면 dev 근거가 있는 단순한 구성을 택한다.
- **최종 선택 규칙.** 학생 단독(또는 학생 + F)이 학생 + column norm보다 0.5%p 안쪽이면, column norm 없는 구성을 최종 후보로 둔다. 이 경우 추론은 질의 하나씩 하는 CE다. 그렇지 않으면 column norm을 `scores.npz` 단계의 "전이적 상품 사전" 단계로 유지하고, 있음·없음 점수를 함께 보고한다.
- temperature, strength, λ, 혼합 비율 같은 연속값은 공개 점수로 고르지 않는다(기존 Kaggle 활용 원칙).

## 9. Step 4: dev Top-300 진단(병행)

1. `prepare-stage2-five`에 깊이 옵션을 추가해 5-review dev 2,000개의 Stage 2 RRF Top-300을 만든다.
2. 앞 200개가 기존 `runs/docexp_s2rrf_five_candidates_20261127/rrf_rows.npz`(SHA-256 `3a7e3749…6e3395c`)와 질의별로 완전히 같은지 확인한다.
3. 201~300위만 D_new e3로 채점하고(약 20만 쌍 + 첨부), 기존 200개 점수와 합친다.
4. 새로 포함된 정답 수, 그중 Top-10 진입 수, 새 후보 때문에 밀려난 기존 정답 수, 순증 R@10을 보고한다.
5. **test 확장 조건:** 5-review dev 순증이 +0.5%p 이상(2,000개 중 +10개 이상)일 때만 test 201~300위를 채점한다. 아니면 중단하고 결과만 기록한다.

## 10. 보류한 것

- **hard 의사 라벨**(상호 최선, 차이 ≥ 1, 5,190개): R3 결과를 본 뒤 결정한다. 쓴다면 양성의 라벨 상품 비율을 67%가 아니라 겹침 추정치 45%에 맞추고, 가중치에 상한을 둔다.
- **처음부터 학습하는 SSL**(tomaarsen 초기화 + 학습 + test 그룹, 3 epoch, 약 8~9시간): 이어 학습 R3가 양성이면 최종 후보용으로 검토한다.
- **GNN:** 상품별 사전과 F를 적용한 뒤에도 특정 유사 상품군에서 정답이 반복적으로 뒤바뀌는 경우가 확인되면 다시 검토한다.
- **2만 개 전체 재학습:** 설계를 확정한 뒤 한 번 한다. 재학습 뒤에는 dev로 평가할 수 없으므로 그 전에 평가값을 확정한다.

## 11. Codex 피드백 요청

1. **R3의 KL 척도.** 교사 `p`는 column norm 점수 `c`, 학생 `q`는 `s/T`의 softmax로 정했다. 학생에게 T 대신 1을 쓰거나 증류 temperature를 따로 두는 쪽이 나은가? λ=1이 적절한가?
2. **R3 혼합 비율과 표본.** 25%(4,500개)를 균등 무작위로 뽑는다. 교사 확신도 가중이나 column norm이 Top-10을 바꾼 질의 위주로 뽑는 것이 나은가? 확증 편향 위험을 함께 평가해 달라.
3. **dev 누수 방지.** SSL 그룹에서 dev 상품 첨부를 빼는 방식 외에 더 나은 방법이 있는가? 예를 들어 test 채점에서도 dev 상품 첨부를 빼는 대조가 필요한가?
4. **Step 1 채점 조건.** 첨부 없이 k=5로 채점한 Top-10 오답을 모든 k의 학습 그룹에 쓰는 것이 타당한가? 첨부 조건으로 따로 채점할 가치가 있는가?
5. **이어 학습 대 처음부터.** 이전 이어 학습은 약했다. 세 팔을 이어 학습으로 비교하고 최종만 처음부터 학습하는 순서가 타당한가?
6. **cascade 깊이.** Top-100으로 줄인 test 채점과 같은 깊이의 기준(column norm@100) 비교가 충분한가?
7. **구현 위험.** 영수증·fingerprint 체계(`training_run` spec 비교, `config_sha256`·`code_sha256` 검사)에서 D_new를 부모로 쓰는 이어 학습과 `--kind train` 채점을 넣을 때 깨질 수 있는 곳을 짚어 달라.
8. **2.4·2.5절 재검토.** 학습 은행 보정을 기각한 근거와 열 방향 손실의 불변성 논증에 반론이 있으면 제시해 달라.

## 부록 A. 2절 재현 방법

모두 로컬 산출물만 쓴다. 리뷰 본문은 읽지 않는다. 학습 상품 목록은 `data/processed/contriever/train_gold.json`의 `item_id`만 사용한다.

| 절 | 입력 | 계산 |
|---|---|---|
| 2.1, 2.2, 2.3, 2.6 | `runs/dnew_stage2_rrf_test_e3/scores.npz`(`rows`, `scores` [19858,200]), `runs/dnew_stage2_rrf_test_candidates/test_candidates.npz`(`catalog_ids`) | `column_penalty(rows, scores, 50000, 0.8879816680611835)`로 `scaled, penalty, mass`를 구한다. column norm = `scaled − 2·penalty`, 상품별 사전 = `scaled − 2·log1p(mass[rows])`. 정렬은 `np.argsort(-x, kind="stable")`. 상호 최선은 column norm 1위 상품 d에 대해 raw logit 기준 열 최댓값 질의가 자신인지로 판정한다. 2.6은 raw 순서 Top-K만 남긴 행렬로 다시 계산한다 |
| 2.4 | `runs/modernbert_train_epoch2_k200_titan12/train_candidates.npz`(`rows` [18000,201], 0열이 정답), `train_epoch_02_logits.npz`, `runs/modernbert_stage2_titan_dev_select/initial_scores.npz`, `execution.json`의 `query_rows`, `runs/modernbert_dev_rrf_top200_20261125/rrf_rows.npz` | 학습 행 softmax(T=1). 오답 질량은 1~200열만 `bincount`한다. dev 점수 = `logit − 2·log1p(mass[dev_rows])`. 집단 평균은 dev 후보 쌍에서 18k 학습 상품 여부로 나눈 평균, 잔차는 penalty에서 집단 평균을 뺀 값이다. raw R@10 0.694가 재현돼야 한다 |
| 2.4 test 쪽 | `runs/modernbert_test_epoch2_k200_3gpu/test_candidates.npz`, `test_epoch_02_logits.npz` | T=1 column norm의 `penalty`를 18k 학습 상품 여부로 나눈 평균을 구한다. 재현율은 column norm이 raw Top-10에 새로 넣은 상품 중 학습 은행 보정도 넣은 비율이다 |
