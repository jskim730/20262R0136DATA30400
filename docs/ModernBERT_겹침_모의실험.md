# ModernBERT 수준 겹침 모의실험

BM25 모의실험(`runs/review_overlap_calibrated_20261126`)에서 확인한 짝 리뷰 근거(리뷰 꼬리 확률, 시각 꼬리 확률)가 ModernBERT 순위 위에서도 이득을 주는지 측정한다. 테스트 라벨과 Kaggle 제출은 사용하지 않는다.

## 설계

- **쿼리**: Stage 1에서 제외된 dev 2,000개. ModernBERT와 Stage 1 Contriever 모두 이 쿼리로 학습하지 않았다.
- **분할**: 상품마다 리뷰 5개의 고정 순열을 하나 만든다(`overlap_split.review_orders`, seed 42). 앞 3개는 질의(probe), 뒤 2개는 참조(reference)다. 모든 학습 상품의 참조도 2개라 리뷰 개수로 정답이 새지 않는다.
- **GPU 단계** (`score-overlap-probes`): 질의 3개만으로 테스트와 같은 파이프라인(Stage 1 epoch 5 MaxSim + BM25 RRF Top-200)의 후보를 만들고, epoch 2로 채점한다. MaxSim은 리뷰 5개를 전제로 하므로 질의를 반복해 5개로 채우되, 집계에는 앞 3개만 쓴다(`LeadingReviews`). 3개의 top-3 평균은 3개 전체의 평균이다.
- **CPU 단계** (`modernbert_overlap_fusion.py`): 같은 분할로 참조 bank를 만든다. 겹침률 20/35/45/55%마다 그 비율의 질의만 bank에 짝 참조를 남긴다. 순수 CE 순위에 리뷰·시각 근거를 더한 logistic을 적합 절반 1,000개로 학습하고, 평가 절반 1,000개에서 비교한다. 45%에서 학습한 모델을 고정해 다른 겹침률에도 적용한다.
- **한계**: column norm은 재현하지 않는다(dev 2,000개는 테스트 19,858개보다 훨씬 희소하다). 질의 3개 대 참조 2개라서 테스트(5대5)보다 근거가 약하고, 이득은 보수적으로 추정된다.

## 1. 서버: 후보와 ModernBERT 점수 (GPU)

`dist/modernbert_overlap_probe_titan_patch_20261126.zip`에 아래 네 파일이 들어 있다. TITAN의 프로젝트 루트에 올려 풀고 tmux에서 실행한다.

- `src/review_matching/modernbert_experiment.py` (새 모드 `score-overlap-probes`)
- `src/review_matching/contriever_submission.py` (`rank_maxsim(..., reviews_used=)`)
- `src/review_matching/overlap_split.py` (새 파일)
- `configs/modernbert_overlap_probe.json` (새 파일)

```bash
unzip -o modernbert_overlap_probe_titan_patch_20261126.zip
tmux new -s overlap-probe
```

이전 채점에 쓴 Python 환경을 활성화하고 `nvidia-smi`로 물리 GPU 1·2가 비어 있는지 확인한다.

```bash
set -o pipefail
RUN=modernbert_overlap_probe_epoch2_k200
gpu1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader) &&
gpu2=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) &&
CUDA_VISIBLE_DEVICES="$gpu1,$gpu2" python -u scripts/modernbert_finetune.py score-overlap-probes \
  --run-id "$RUN" --train-run runs/modernbert_train_from_titan --epoch 2 \
  --device cuda:0 --catalog-device cpu --encode-batch 8 --score-gpus 0 1 \
  --precision float32 --batch-size 8 --offline \
  2>&1 | tee -a "runs/$RUN.log"
```

- 부모 프로세스는 물리 GPU 1(`cuda:0`)에서 Stage 1 MaxSim 후보를 만든다. `--catalog-device cpu`는 상품 토큰 벡터(약 4.6 GiB)를 RAM에 둬서 채점 워커의 VRAM을 비워 둔다. `--device cpu`로 두면 카탈로그 5만 개를 CPU로 인코딩하므로 쓰지 않는다.
- ModernBERT 채점은 두 GPU가 1,000개 쿼리씩 나눠 맡는다. 2,000 × 200 = 400,000쌍이고, 5개 리뷰 기준 TITAN Xp 23.18 pairs/s를 적용하면 약 2.4시간이다. 질의가 3개 리뷰라서 실제로는 더 짧을 것이다. `--top-k 100`을 주면 절반이 된다(dev 기준 CE R@100 0.920, R@200 0.932).
- TITAN에서 Stage 1 MaxSim을 처음 돌린다면 `facebook/contriever-msmarco` 캐시가 없을 수 있다. 그 경우 첫 실행에서 `--offline`을 빼서 내려받는다.
- 중단 후에는 같은 명령에 `--resume`을 붙인다. 로그는 `tail -f runs/$RUN.log`로 본다.

## 2. 로컬: 리뷰 근거 결합 (CPU)

서버의 `runs/$RUN/`에서 다음 네 파일을 로컬 같은 경로로 가져온다: `execution.json`, `summary.json`, `probe_candidates.npz`, `probe_epoch_02_logits.npz`.

```powershell
.venv\Scripts\python.exe scripts/modernbert_overlap_fusion.py --score-run runs/modernbert_overlap_probe_epoch2_k200 --run-id modernbert_overlap_fusion_epoch2_k200
```

## 3. 결과 읽는 법

`runs/<run-id>/summary.json`의 `scenarios["0.45"]`:

| 키 | 의미 |
|---|---|
| `base_assessment_recall_at_10` | 질의 3개 기준 순수 CE의 R@10 |
| `methods.ce_only.vs_pure_ce` | CE 특징만 넣은 logistic. 순수 CE와 거의 같아야 한다 |
| `comparisons.ce_text_time_vs_ce_only` | **핵심 비교.** 리뷰+시각 근거의 순이득. `overlap`(짝 있음)과 `no_overlap`(짝 없음)을 따로 본다 |
| `comparisons.ce_expanded_text_time_vs_ce_text_time` | 후보 풀 밖 리뷰 검색 결과까지 넣은 추가 이득 |
| `methods.*.frozen_at_main_rate_vs_pure_ce` (다른 겹침률) | 45%에서 학습한 모델을 20~55%에 그대로 적용한 결과 |
| `null_calibration.positive` | 같은 분할에서 짝 참조를 1위로 찾는 비율 등 판별 난이도 |

판단 기준: `no_overlap`의 손실이 유의하지 않으면서 전체 이득의 95% 구간이 0을 넘으면 테스트 적용(5대5 리뷰, column norm 이후)을 설계한다.

## 결과 (2026-11-27)

`runs/modernbert_overlap_fusion_epoch2_k200`: 질의 3개 기준 순수 CE의 평가 절반 R@10은 0.577이다. 겹침률 45%에서 다음과 같다.

| 모델 | 전체 | 짝 있음 | 짝 없음 |
|---|---|---|---|
| `ce_time` | 0.614 | 0.656 | 0.580 |
| `ce_text_time` | 0.611 (+50/−16, 95% 구간 +1.9~+5.0%p) | 0.653 | 0.576 |

- 리뷰 TF-IDF 꼬리만으로는 CE 위에서 유의한 이득이 없었다(+0.4%p). 이득은 시각 꼬리에서 나온다.
- 45%로 적합한 모델을 고정하면 20~55% 겹침률에서 +2.3~4.6%p였다.
- CE 확신도가 높은 실제 테스트-학습 짝 1,069쌍의 시각 간격과 시각 순위는 모의실험의 분할 짝과 비슷했다. 분할 때문에 생긴 착시가 아니다.

## 4. 테스트 적용과 제출 파일

```powershell
.venv\Scripts\python.exe scripts/overlap_submission.py --method ce_time --run-id overlap_submission_ce_time_20261127
```

- dev 2,000개 전체(겹침률 45%)로 결합 모델을 다시 적합한다. 테스트 쿼리 리뷰 5개를 학습 상품 리뷰 5개와 비교해 근거를 만든다.
- CE 특징에는 0.74347 제출을 만든 column norm 점수를 쓴다. 실행 시 그 CSV를 정확히 재현하는지 검증한다.
- 5대5에서 텍스트 꼬리의 분포가 위로 이동했다(train 후보 중앙값 2.10 → 2.67). 그래서 시각만 쓰는 `ce_time`을 먼저 제출한다. 시각 꼬리 분포는 dev와 테스트가 거의 같다(중앙값 0.37 / 0.39).
- 제출 파일: `runs/overlap_submission_ce_time_20261127/overlap_submission.csv`. 대안 `ce_text_time`은 `runs/overlap_submission_ce_text_time_20261127/`에 있다.

### Kaggle 결과 (2026-11-27, 사용자 보고)

| 제출 | Kaggle R@10 |
|---|---|
| column norm + `ce_time` | 0.77923 |
| column norm + `ce_text` | 0.76503 |
| column norm + `ce_text_time` | 0.79856 |
| column norm + `ce_text_time`, TF-IDF를 학습 리뷰로만 적합 | **0.79897** |
| column norm 없이 순수 CE + `ce_text_time` | 0.77379 |

- 시각 근거의 예측(+3.7%p)은 test에서 맞았다(+3.6%p). 텍스트 근거는 3대2 모의실험에서 유의하지 않았지만, 5대5인 test에서는 +2.2%p였다. 모의실험이 텍스트 효과를 과소평가한다.
- 텍스트와 시각의 효과는 거의 가산적이다. column norm은 짝 근거 위에서도 +2.5%p를 더한다.
- 현재 기본 설정은 `idf_source: references`다(학습 리뷰로만 IDF 적합, 테스트 질의에 의존하지 않음). 이전 0.79856 파일을 재현하려면 `--idf-source all`을 준다. 기록: `reports/overlap_submission_kaggle_20261127.json`.

## 검증

- `tests/test_modernbert_overlap_fusion.py`, `tests/test_contriever_leading_reviews.py`, `tests/test_overlap_submission.py`
- CPU smoke(검증용 64-token 설정, dev 24개, 카탈로그 280개, depth 12): `runs/modernbert_overlap_probe_cpu_smoke_20261126`, `runs/modernbert_overlap_fusion_cpu_smoke_20261126`. smoke 수치는 성능이 아니라 실행 경로 확인용이다.
