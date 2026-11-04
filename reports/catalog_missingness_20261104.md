# Catalog 필드 누락과 기존 검색 결과 진단

기존 원본 입력 BM25/E5 Top-2 결과만 재집계했다. 새 인덱스·토큰화·인코딩·검색·학습은 실행하지 않았다.
새 cleaning 데이터셋의 검색 성능이 아니다. 모든 결과는 20,000개 개발 쿼리의 관측 비교다.

## 누락 현황

빈 문자열/strip 후 빈 문자열을 누락으로 정의한다. 원본과 cleaning catalog의 누락 mask는 동일하다.

| 필드 | Catalog 빈 제품 | 정답 상품이 빈 query | 해당 정답의 고유 상품 |
|---|---:|---:|---:|
| title | 0 | 0 | 0 |
| store | 28 | 12 | 12 |
| features | 1,229 | 401 | 401 |
| description | 19,837 | 8,467 | 8,467 |

## Description 그룹의 검색 성능

| 정답 description | query 수 | BM25 R@10 | Dense Top-2 R@10 | BM25 R@100 | Dense Top-2 R@100 | Dense R@1000 |
|---|---:|---:|---:|---:|---:|---:|
| blank | 8,467 | 38.313% | 47.230% | 78.564% | 84.457% | 98.287% |
| present | 11,533 | 40.215% | 47.689% | 73.849% | 80.950% | 97.225% |

## Features/description 결합

| 정답 상품 상태 | Catalog 제품 | query 수 | BM25 R@10 | Dense R@10 |
|---|---:|---:|---:|---:|
| features_blank_description_blank | 0 | 0 | N/A | N/A |
| features_blank_description_present | 1,229 | 401 | 44.140% | 44.888% |
| features_present_description_blank | 19,837 | 8,467 | 38.313% | 47.230% |
| features_present_description_present | 28,934 | 11,132 | 40.074% | 47.790% |

## Description 그룹 차이의 구성 보정

두 description 그룹 모두 최소 10개 query가 있는 공통 stratum에 한정한다. 각 stratum의 두 그룹 합계 query 수를 가중치로 사용한다.
이 비교는 카테고리/길이 구성을 일부 맞춘 기술통계이며, 인과 효과나 독립 검증 성능이 아니다.
길이는 description을 제외한 title/store/features의 Unicode 문자 수다. 구간 경계와 최소 표본수는 config에 고정했다.

| 보정 기준 | 공통 strata | 포함 query | 포함 비율 | BM25 차이: 존재−누락 | Dense 차이: 존재−누락 |
|---|---:|---:|---:|---:|---:|
| exact_category | 167 | 13,130 | 65.650% | -1.083%p | -2.428%p |
| non_description_character_length | 6 | 19,998 | 99.990% | -0.713%p | +0.390%p |
| category_and_non_description_length | 111 | 6,403 | 32.015% | -4.314%p | -2.152%p |

## 해석과 다음 후보

- Description 누락 그룹의 R@10은 낮지만, R@100은 두 retriever 모두 더 높다. 누락 때문에 정답을 찾지 못한다는 단일 설명을 지지하지 않는다.
- 카테고리·나머지 필드 정보량·제품 난이도·경쟁 후보·토큰 잘림 등이 함께 달라진다. 그룹 차이를 누락의 인과 효과로 해석하지 않는다.
- 기존 BM25는 네 필드를 연결하고 k1=8, b=1로 전체 길이를 정규화한다. 필드별 신뢰도/길이 분포를 분리하지 않는다.
- BM25F는 필드별 길이 정규화와 가중치를 적용한 TF를 합친 뒤 포화시킨다. 필드별 BM25 점수의 단순 가중합과 구분해야 한다.
- BM25F는 남아 있는 title/features 등의 활용과 길이 정규화 문제를 개선할 후보이며, 존재하지 않는 description의 정보를 복구하지는 않는다.
- 누락 필드의 TF 기여는 0으로 정의하고, b_f=1인 빈 필드는 계산에서 건너뛰어 0/0을 피한다. 전체 field 평균 길이/DF 정의도 명시해야 한다.
- 먼저 동일 cleaning·동일 전체 catalog·동일 query/검증 분할에서 concat BM25, field weight만 적용한 방법, BM25F를 구분하여 비교하는 것이 적절하다.
- Dense에는 BM25F가 직접 적용되지 않는다. 필드별 인코딩/score 결합, 누락 mask 및 존재 필드 가중치 처리 등을 별도 후보로 비교한다.
- 누락 자체의 영향은 동일 query에서 catalog 전체의 description을 빼는 paired ablation 등으로 분리한다. 특정 정답 상품에만 처리하는 평가는 피한다.
- 새로운 필드 가중치는 고정된 validation/OOF에서 선택한다. 그룹별 R@10/R@100과 전체 R@10을 함께 보고, 작은 누락 그룹은 과해석하지 않는다.
- 이번 작업은 진단만 수행했으며 BM25F 구현/가중치 선택/재검색은 하지 않았다.

BM25F 정의 출처: [Craswell, Zaragoza & Robertson, Microsoft Cambridge at TREC–14, §2](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/craswell_trec05.pdf).

## 재현

```powershell
& .\.venv\Scripts\python.exe scripts/check_catalog_missingness.py --config configs/catalog_missingness_diagnostics.json
```

원본 manifest 및 필요한 저장 산출물 해시/ID/순서/정답을 검증하고 전체 기준선 metric을 재계산했다.
BM25는 top-100 밖 정답의 정확한 순위를 알 수 없으므로 R@1000을 계산하지 않았다.
재실행 시 config를 복사하고 새 report_stem을 지정한다. 세부 field/결합/보정 통계와 provenance는 같은 이름의 JSON에 기록했다.
