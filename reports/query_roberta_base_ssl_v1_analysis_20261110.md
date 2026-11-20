# RoBERTa query category 분류/SSL 결과와 후속 결정

2026-11-10 KST. 반환 ZIP: `C:/Users/carpe/Downloads/query_roberta_base_ssl_v1_results.zip`.
결과를 `runs/query_roberta_base_ssl_v1/`에 가져왔으며 원본 ZIP과 기존 baseline은 변경하지 않았다.

## 결정

**Query category path 라벨링은 포기하지 않는다. 추가 지도학습 대조군을 둔 제한된 후속 실험을 한 번 진행하는 것이 타당하다.**
다음 우선순위는 backbone 교체나 동일 SSL round의 반복이 아니라, 현재 best에서의
`지도학습만 계속` 대 `같은 지도학습 + 현재 SSL` 비교다. 이번 요청에서는 결과 분석과 결정을 기록했으며 GPU 학습은 시작하지 않았다.

전체 경로 66.3%는 모든 query에 확정 라벨을 부여하기에는 부족하다. 그러나 마지막 epoch까지
Top-1과 NLL이 개선됐으므로 query에서 경로를 예측하는 접근의 한계나 수렴을 보여 주는 결과도 아니다.
상위 경로나 확률을 보조 정보로 쓰는 가능성은 남아 있다. 이는 검색 개선을 이미 확인했다는 뜻은 아니다.

## 확인한 결과

입력은 리뷰 다섯 개뿐이며 각 리뷰 최대 512 token, CLS 평균, RoBERTa-base 전체 fine-tuning,
13/38/136/500 node의 conditional path head다. Seed 42, train 18,000 / validation 2,000,
SSL pool은 라벨 없는 test query 19,858개다. 실제 runtime config와 code identity를 검증했다.
입력 ZIP manifest의 초기 모델 설명은 DeBERTa-large지만 실행 config는 고정 revision의 RoBERTa-base이며,
공통 데이터 bundle을 재사용한 설계와 일치한다.

| 단계 | 누적 labeled epoch | Full-path Top-1 | Top-3 | Macro F1 | NLL |
|---|---:|---:|---:|---:|---:|
| Supervised best | 5 | 63.05% | 83.90% | 45.85% | 1.4742 |
| SSL round 1 best | 7 | 64.90% | 84.75% | 48.69% | 1.3846 |
| SSL round 2 best | 9 | **66.30%** | **85.45%** | **50.75%** | **1.3310** |

세 단계 모두 각 단계의 마지막 epoch가 best다. 지도학습 4→5 epoch의 Top-1은 60.8→63.05%,
마지막 SSL stage 1→2 epoch는 64.95→66.30%였다. 심한 과적합으로 validation NLL이 반등하는 패턴은 없다.
다만 training loss 곡선이 반환되지 않았으므로 이를 근거로 underfitting을 확정하지 않는다.
최종 train in-sample Top-1은 76.51%, validation은 66.30%다. 일반화 차이도 남아 있다.

지도학습 best와 최종 best 사이에 새로 맞힌 query는 101개, 새로 틀린 query는 36개이며 순증 65개다.
차이는 +3.25%p, paired query bootstrap 95% 구간은 +2.10~+4.40%p다(seed 42, 20,000 draws).
이는 선택된 checkpoint 사이의 개발 표본 비교이며, checkpoint 선택 편향을 보정한 독립 검정이나 SSL의 인과적 효과는 아니다.

최종 예측 leaf의 조상 경로 기준 정확도는 1단계 95.85%, 2단계 87.80%, 3단계 81.25%, 전체 66.30%다.
상위 개념 예측과 세부 leaf 결정의 난이도가 다르다. 전체 경로만 성공/실패로 평가하면 이 차이를 놓친다.

## 핵심 교훈: SSL 효과는 아직 분리되지 않았다

| Teacher → student | confidence ≥ 0.95 채택 | 전체 pool 대비 | 포함 leaf 수 / 500 |
|---|---:|---:|---:|
| Supervised → SSL 1 | 217 / 19,858 | 1.09% | 21 |
| SSL 1 → SSL 2 | 364 / 19,858 | 1.83% | 33 |

채택된 label은 소수 class에 집중됐다. 상위 10개 class가 채택 query의 각각 70.05%, 56.87%를 차지했다.
이는 새로운 세부 class 전체에 SSL 신호가 넓게 퍼진 실험이 아니다.

두 SSL stage는 labeled 18,000개를 각각 2 epoch씩 계속 학습했다. 추가 labeled 노출은 총 72,000회,
기록된 pseudo-label backward 노출은 392+660=1,052회다. 후자는 고유 query 수가 아니며 일부 skipped update도 포함할 수 있다.
SSL loss는 채택 query 수가 아니라 sampled unlabeled 전체 batch 크기로 나누므로 낮은 acceptance에서는 신호도 약해진다.
노출 횟수만으로 실제 gradient 크기를 확정할 수는 없지만, **+3.25%p를 SSL만의 성과로 해석할 근거는 부족하다.**
각 stage에서 optimizer/scheduler를 새로 만들고 supervised learning rate의 0.5배를 적용했으므로,
추가 epoch와 scheduler restart도 통제해야 한다.

## Confidence와 부분 경로

최종 full-path confidence의 고정 gate 결과:

| Gate | Validation precision | Validation coverage | Test coverage |
|---|---:|---:|---:|
| ≥ 0.80 | 93.99% | 29.10% | 12.90% (2,562개) |
| ≥ 0.90 | 96.94% | 18.00% | 5.86% (1,164개) |
| ≥ 0.95 | 96.83% | 11.05% | 2.72% (540개) |

Threshold를 validation에 맞춰 최대 coverage를 고르면 observed precision 약 95%에서 coverage는 26.55%다.
같은 validation에서 threshold를 고르고 평가했으므로 독립적인 precision 보장은 아니다.
특히 test confidence 분포가 낮다. 이 차이만으로 test 정확도나 분포 차이의 원인을 확정할 수 없다.
따라서 0.95를 유지한 SSL round만 계속 늘리거나 validation precision만 믿고 threshold를 크게 낮추는 것은 우선순위가 낮다.

부분 경로는 leaf 확률을 descendant별로 합산한 marginal로도 진단했다.
2단계 marginal argmax의 전체 validation 정확도는 87.15%이며, marginal confidence ≥ 0.90에서
coverage 69.0%, precision 96.52%였다. 이 gate는 상위 2단계 prefix만 지지하며 전체 leaf 라벨을 지지하지 않는다.
위 87.80%는 최선 leaf의 조상 기준이므로 marginal argmax 87.15%와 구분한다.
부분 경로/soft probability는 후속 검색 실험의 후보이며 이번에 검색 이점을 측정하지 않았다.

## 다음 실험과 중단 조건

1. Drive의 `ssl_02/best.pt`를 공통 초기 가중치로 보존한다. ZIP에는 가중치가 없어 로컬에서는 다시 학습하거나 추론하지 않았다.
2. 같은 18k/2k split에서 A=추가 지도학습, B=동일 지도학습+현재 SSL을 비교한다. Backbone과 tokenizer를 유지한다.
   두 조건의 labeled batch, seed, 업데이트 수, optimizer 초기화, LR와 scheduler를 맞춘다.
   첫 비교의 SSL threshold는 0.95로 고정해 threshold 변경 효과를 섞지 않는다.
3. 먼저 두 조건을 각각 2 epoch만 실행한다. 기존 선택 규칙 `(Top-1, -NLL)`로 현재 best를 적어도 한 조건이
   갱신했을 때만 두 조건 모두 동일한 2 epoch block을 한 번 더 허용한다. 최대 각 4 epoch로 제한한다.
   다음 block은 각 조건에서 같은 규칙으로 선택한 checkpoint를 이어 받고 optimizer/scheduler 재시작 규칙도 맞춘다.
   동일 seed로도 SSL 연산이 RNG를 소비하므로 dropout mask까지 동일하다고 주장하지 않는다.
4. A가 B와 비슷하면 이후 classifier 실험에서 SSL의 우선순위를 내리고 지도학습 결과를 사용한다.
   B의 추가 이점은 같은 학습량의 A에 대한 paired 비교로 보고한다. 단일 seed/dev 비교의 한계는 유지한다.
5. 첫 block에서 두 조건 모두 현재 best를 갱신하지 못하거나 허용된 마지막 block까지 끝나면 classifier 확대를 멈춘다.
   Full path를 모든 query에 강제하거나 classifier 정확도를 끝없이 올리는 방향으로 확대하지 않는다.

기존 stage 시간은 supervised 109.9분, SSL 1 45.0분, SSL 2 45.4분이다.
이는 반환된 학습 stage 누적 기록이며 teacher 생성·전체 export·업로드 시간까지 포함한 전체 wall time은 아니다.
비슷한 환경이라면 각 2 epoch의 첫 비교는 합계 약 90분의 stage 시간이 드는 규모다.
이는 과거 실측 기반 추정이며 추가 teacher 생성 등 비용은 별도다.

이 계획은 결정용 제안이며 새 continuation CLI/config나 학습 run을 구현·실행했다는 의미가 아니다.
기존 run의 `--resume`은 다른 설정의 새 실험용 초기화가 아니므로 이를 임의로 재사용하면 안 된다.

## 검색 관점의 최종 판단 기준

이전 BM25 prefix 추가와 frozen LoRA query prefix/vector 혼합에서 R@10 이점이 뚜렷하지 않았다는 사실은 유지한다.
그 실험들은 이번 전용 분류기를 사용한 category-conditioned retriever 추가 학습을 검증하지 않았다.
따라서 그 결과로 분류기 자체를 포기하거나 향후 category-aware 학습의 실패를 확정하지 않는다.

동시에 최종 목표는 상품 R@10이다. 위 제한된 classifier 비교 다음에는
**동일 예산 retrieval-only 추가 학습 대 category-conditioned 추가 학습**을 비교해야 한다.
원본 adapter, 새 teacher 및 retriever 각각의 label 노출을 함께 감사하고 학습/평가 분할을 맞춘다.
기존 retrieval 4k outer나 새 classifier 2k valid를 자동으로 독립 검색 holdout이라고 부르지 않는다.
상품 벡터도 각 retriever와 일치시켜야 한다.
현재 classifier 예측을 동결 retriever에 그대로 넣어 개선이 없다는 결과만으로 이 학습 가설을 대신 평가하지 않는다.
Category-conditioned 조건이 대조군보다 검색 지표를 개선하지 못하면 현재 프로젝트에서는 해당 분기를 중단한다.

## 검증과 제한

- 결과 ZIP CRC, 파일 해시, prediction receipt를 확인했다. 입력 bundle 및 canonical processed 데이터 해시가 일치했다.
- `data/source_manifest.json`의 제공 원본 7개를 실제 SHA-256과 크기로 검증했다.
- 리뷰 전용 입력, query 순서, taxonomy, labels, seed 42의 층화 split을 확인했다. 리뷰 원문은 출력하지 않았다.
- 실제 코드와 run 및 세 stage identity를 재현했다. 세 단계의 모든 classification metric과 per-class 값을 재계산했다.
- 두 pseudo cache의 해시, 채택 수, leaf 분포와 39,858개 전체 export의 ID/역할/Top-3/confidence를 검증했다.
- 별도 export와 stage validation 추론의 11개 query에서 미세한 확률 차이가 있었지만 Top-1/Top-3는 모두 같았다.
  최대 확률 차이는 0.001361이다. 다른 모집단의 length-sorted FP16 batch 차이와 양립하지만 가중치 재추론으로 원인을 확정하지 않았다.
- 반환 ZIP에는 checkpoint가 없다. 기록된 checkpoint 해시 사이의 일치는 확인했지만 실제 가중치 해시와 재추론은 검증하지 못했다.
- Validation은 epoch/round/threshold 선택에 쓴 개발 표본이다. Train은 in-sample, test는 transductive이며 test 정확도는 모른다.
- 이번 새 분류기의 retrieval R@10과 Kaggle 점수는 측정되지 않았다.

재실행:

```powershell
.\.venv\Scripts\python.exe runs/query_roberta_base_ssl_v1/analyze_20261110.py
```

집계 상세: `reports/query_roberta_base_ssl_v1_analysis_20261110.json`.
가져오기 기록: `runs/query_roberta_base_ssl_v1/import_receipt.json`.
