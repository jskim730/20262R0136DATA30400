# Qwen reranker 입력 길이 측정 — 2026-11-09 KST

## 측정 조건

- 모델 tokenizer: `Qwen/Qwen3-Reranker-0.6B`, revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`.
- canonical processed train 20,000 queries, test 19,858 queries, catalog 50,000개를 사용했다. 원본 7개 size/SHA-256과 processed/raw 연결 및 보존 계약을 검증했다.
- 리뷰 5개를 `Review 1:`부터 순서대로 연결하고, 상품의 비어 있지 않은 title/store/features/description을 label과 함께 입력했다. 설계안의 exact-product instruction과 공식 Transformers 예시 prefix/suffix를 사용했다.
- instruction, separator, prefix/suffix를 포함한 pair 전체를 truncation 없이 실제 tokenizer로 계산했다. prefix/suffix는 48 tokens다. 서로 다른 텍스트의 token 수를 단순 합산해 pair 길이를 추정하지 않았다.
- 정답 pair는 labeled 20,000개 전체를 측정했다. 이는 입력 길이 분석이며 retrieval holdout 성능 평가가 아니다.
- test는 seed 42로 query 2,000개를 비복원 추출하고, 현재 LoRA Top-3 제출 파일의 실제 top-10 상품과 결합한 20,000 pairs를 측정했다. **top-100/200 전체 후보의 길이 분포를 측정한 것은 아니다.**
- 원문 출력이나 외부 전송 없이 로컬에서 처리했다. GPU model forward, 학습, Recall@10 평가, 처리 속도 benchmark는 수행하지 않았다.

## 결과

| 전체 pair 제한 | 정답 pair 20,000개 초과율 | test 검색 후보 20,000 pairs 표본 초과율 |
|---|---:|---:|
| 1,024 | 25.325% | 24.485% |
| 1,532 | 6.150% | 8.010% |
| 1,536 | 6.065% | 7.920% |
| 2,048 | 1.890% | 3.020% |
| 3,072 | 0.290% | 0.420% |
| 4,096 | 0.095% | 0.115% |

| 길이 통계 | 정답 pair 전체 | test 검색 후보 표본 |
|---|---:|---:|
| 평균 | 872.07 | 864.22 |
| 중앙값 | 782 | 734 |
| 95 percentile | 1,615.05 | 1,788 |
| 99 percentile | 2,413.05 | 2,576 |
| 최댓값 | 8,976 | 7,105 |

test 표본의 query 중 top-10 후보 하나라도 1,536을 넘는 비율은 14.7%다. pair 초과율 7.92%와 query 단위 초과율은 다르다.

## 고정 필드 상한에 대한 주의

- 리뷰 하나의 text가 160 tokens를 넘는 비율: train 13.66%, test 14.73%.
- 리뷰 5개 중 하나라도 160을 넘는 query 비율: train 38.385%, test 39.631%.
- 모든 리뷰에 재분배 없이 160-token hard cap을 적용하면 보존되는 리뷰 token 비율은 train 81.161%, test 79.142%다. 이는 의미 정보나 정확도 보존율이 아니다.
- catalog features가 192 tokens를 넘는 상품은 43.524%, description이 256을 넘는 상품은 10.572%다.
- 설계안에는 남는 예산 재분배가 제안돼 있다. 위 숫자는 재분배 없이 초기 상한을 고정했을 때의 진단이며, 아직 구현되지 않은 최종 serializer의 실제 손실률이 아니다.

전체 pair가 제한 이내면 원문을 그대로 사용하고, 초과하는 pair에만 리뷰/상품 필드 예산을 재분배하는 구현을 권장한다. 1,536은 대부분 입력에 충분하지만 tail 입력에서 손실이 있으며, 2,048은 표본 초과율을 7.92%에서 3.02%로 줄인다. 최종 선택은 같은 후보·split에서 1,536/2,048의 Recall@10과 GPU 시간·VRAM을 측정해 결정해야 한다.

## 검증 기록

- [전체 집계와 입력/tokenizer hash](../runs/qwen_reranker_lengths_20261109/summary.json)
- [원문 없는 token 길이 배열](../runs/qwen_reranker_lengths_20261109/lengths.npz)
- 원본/전처리 데이터와 제출 파일 hash를 검증했다. 대표 3개 pair의 단일 인코딩과 batch 인코딩 길이가 일치했고, 저장한 모든 수치 배열의 유한성을 확인했다.
- 약 180초는 로컬 CPU의 데이터 검증·tokenization 진단 실행 시간이다. cross-encoder 학습/추론 시간의 추정치가 아니다.

기존 학습 config와 checkpoint는 변경하지 않았다. 참고: [공식 Qwen 모델 카드 및 입력 예시](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).
