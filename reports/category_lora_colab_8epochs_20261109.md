# Category LoRA 8 epoch 결과 검토

검토일은 2026-11-09 KST이다. 반환 ZIP을 검증하고 `runs/category_lora_fold0_8epochs_v1/`에 가져왔다.

- 원본 ZIP은 `C:/Users/carpe/Downloads/category_lora_fold0_8epochs_v1_results.zip`이다.
- ZIP SHA-256은 `17512be331847c493cafc038b8be1df4dae81441902e59755347cecc12398cab`이다.
- 검증 기록과 가져온 파일별 해시는 run 폴더의 `import_receipt.json`에 있다.

고정된 LoRA fold 0의 학습 14,400개, validation 1,600개, outer 4,000개를 사용했다. Outer는 앞선 실험에서 사용한 개발 분할이다. 제목과 특징을 최대 256토큰으로 인코딩하고 전체 경로 500개에 대한 CE를 학습했다. 초기 검색 어댑터를 사용했으며 microbatch와 effective batch는 모두 32, 평가 batch는 64이다. Tesla T4와 FP16에서 학습·평가 루프에 87.33분이 기록됐다.

**최종 지표**

| 모델 | Outer 정답 수 | Top-1 | Top-3 | Macro precision | NLL |
|---|---:|---:|---:|---:|---:|
| F1 | 3,222 / 4,000 | 80.550% | 93.225% | 77.210% | 0.763265 |
| Category LoRA, epoch 7 | 3,225 / 4,000 | 80.625% | 93.875% | 77.343% | 0.728650 |

Top-1은 3개, Top-3는 26개 상품이 순증했다. 상품별 오답의 겹침은 이 집계만으로 알 수 없다.

**학습 종료 구간**

| Epoch | Validation Top-1 | 정답 수 | Validation Top-3 | Validation NLL |
|---|---:|---:|---:|---:|
| 6 | 78.8125% | 1,261 / 1,600 | 93.5625% | 0.777385 |
| 7 | 80.1250% | 1,282 / 1,600 | 93.4375% | 0.759660 |
| 8 | 80.0625% | 1,281 / 1,600 | 93.8125% | 0.753331 |

Epoch 7이 validation Top-1 우선, NLL 동률 비교 규칙에 맞게 선택됐다. Epoch 8의 Top-1 감소는 1개 상품이고 NLL과 Top-3는 개선됐다. 이 구간만으로 과적합이나 완전한 수렴을 확정하기 어렵다. 종료 시 scheduler의 학습률은 두 parameter group 모두 0이다.

**Validation에서 선택한 precision 임계값**

| 모델 | Validation 목표 | Outer precision | Outer coverage | Outer 허용 상품 수 |
|---|---:|---:|---:|---:|
| F1 | 95% | 93.813% | 56.975% | 2,279 |
| Category LoRA | 95% | 95.124% | 54.350% | 2,174 |
| F1 | 97% | 98.250% | 28.575% | 1,143 |
| Category LoRA | 97% | 96.830% | 43.375% | 1,735 |

Category LoRA의 임계값은 각각 0.8450641632, 0.9131402969이다. 서로 다른 실제 precision에서의 coverage이므로, coverage 증가만으로 우위를 판단하지 않는다. 목표 97%의 LoRA 정책은 outer에서 97%에 미달했다.

**체크포인트 검증**

- ZIP CRC와 원래 업로드 입력 manifest의 SHA-256이 일치했다.
- `best.pt`의 SHA-256은 `summary.json`과 일치하며 epoch 7을 담고 있다.
- `category_head.pt`의 4개 tensor와 어댑터의 96개 LoRA tensor가 `best.pt`와 정확히 일치했다.
- `last.pt`는 epoch 8, update 3,600, 다음 위치 0, best epoch 7을 기록한다. 내부 history와 반환 `history.json`이 일치한다.
- 학습 가능한 가중치는 유한하며 FP16 update skip은 0이다.
- 검증 범위는 입력 provenance, 체크포인트 정합성, 지표 및 라벨 구조이다.

**카탈로그 라벨 검증과 사용 범위**

`catalog_categories.jsonl`의 50,000개 ID와 순서가 현재 processed catalog와 일치한다. 제공 경로 20,000개는 원래 라벨과 정확히 일치하며, 예측 30,000개는 taxonomy 내의 경로와 유한한 confidence를 가진다. 예측에는 499개 경로가 등장한다.

| 미라벨 30,000개에 적용한 기준 | 통과 상품 수 | 비율 |
|---|---:|---:|
| Validation 목표 95% 임계값 0.8450641632 | 13,456 | 44.853% |
| Validation 목표 97% 임계값 0.9131402969 | 9,718 | 32.393% |

위 숫자는 confidence 기준 통과량이다. 미라벨 상품의 실제 precision은 정답 라벨로 측정되지 않았다.

이 파일은 제공 라벨을 모두 활용하는 최종 카탈로그로 사용할 수 있다. 기존 fold의 후속 reranking 평가에서는 `provided` 항목에 validation 및 outer 정답 상품의 경로가 포함된다는 점을 반영해야 한다. 학습 fold의 제공 라벨을 사용하고 validation/outer 상품은 모델 예측 경로로 대체한 카탈로그를 구성해야 해당 분할의 라벨을 입력에 제공하지 않는 비교가 된다.

F1과 Category LoRA를 결합하려면 두 모델의 validation 및 outer 상품별 확률이 필요하다. 반환된 카탈로그 파일은 기존 라벨 20,000개를 그대로 보존하므로 이 파일에서 해당 평가 상품의 LoRA 예측 확률을 복원할 수 없다. 선택 모델을 다시 추론해 확률을 저장한 뒤 validation에서 결합 비중을 선택할 수 있다.
