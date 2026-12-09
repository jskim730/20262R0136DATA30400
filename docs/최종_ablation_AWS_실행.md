# 최종 ablation 두 개: C_new 대조군과 R2_FULL 전체 데이터 학습

> 개발 당시 기록이다. 본문의 명령과 `src/`·`scripts/` 경로는 정리 전 구조(commit `5d73d4f`) 기준이며, 현재 실행 방법은 [최종 제출 재현 안내](R2_FULL_재현.md)를 따른다.

보고서용으로 두 실험을 사전 등록한다. 판정 기준은 결과를 보기 전인 2026-12-02에 정했고, 이후 바꾸지 않는다. AWS L4에서 학습하고, TITAN에서 채점하고, 로컬 CPU에서 제출 CSV를 만든다. Kaggle 점수는 모두 사용자 보고값이다.

| 실험 | 답하는 질문 | 학습 | 판정 근거 |
|---|---|---|---|
| C_new | 첨부 리뷰와 날짜 입력이 CE에 더하는 값. 초기화·학습량·질의 길이 분포는 D_new와 같다 | 공개 체크포인트에서 3 epoch, 첨부·날짜 끔 | dev(3-review 45%, 5-review) + Kaggle |
| R2_FULL | 학습 질의를 18,000개에서 dev 포함 20,000개로 늘린 효과 | D_new e3에서 R2 방식으로 1 epoch, 1,250 업데이트 | Kaggle만 (dev가 학습에 들어가 in-sample) |

## 1. C_new: 문서 확장의 정식 대조군

### 설계 (기존 설계서 그대로)

[문서확장 CE 실험 설계](문서확장_CE_실험_설계.md)의 C_new를 처음으로 실제 학습한다. D_new와 같은 `tomaarsen` 공개 체크포인트, 같은 LR(1e-5), 같은 k 분포, 같은 2,048 길이, 같은 mining 캐시를 쓴다. 다른 점은 모든 그룹에서 첨부와 날짜 접두어를 끈 것뿐이다. 설정 파일 `configs/modernbert_document_expansion.json`(SHA-256 `161b06cc…`)과 입력 인코더 코드는 D_new 학습 때와 같으므로, 기존 D_new 채점 결과를 그대로 비교에 쓸 수 있다.

### 사전 등록 비교

- **주 비교(dev):** Stage 2 RRF 후보에서 `select`(C_new와 D_new를 함께 넣는 정식 대조)로 C_new epoch을 fit 절반에서 고른다. assessment 절반 45% 겹침에서 `D_new_vs_C_new`의 R@10 차이와 paired bootstrap 95% 구간을 보고한다. fusion 없는 순수 CE 비교(`D_new_pure_vs_C_new_pure`)와 20·35·55% 민감도도 함께 보고한다.
- **보조(dev):** 5-review dev 2,000개의 `D_new_vs_C_new`와 `D_new_pure_vs_C_new_pure`.
- **Kaggle:** D_new e3 Top-200 제출과 같은 경로(`submit`, 기본 fusion `ce_text_time`)로 4개 CSV를 만든다. 비교 기준은 D_new raw 0.78759, raw+F 0.79685, column norm 0.81710, column norm+F 0.82425다. assessment 상태가 `pass`/`inconclusive`가 아니면 `submit`이 막히므로 `submit-raw`로 raw만 낸다.
- **해석:** 이 실험은 채택 여부를 정하지 않는다. 문서 확장의 기여를 보고하는 ablation이다. "첨부의 효과"는 첨부와 날짜를 함께 끈 차이로 보고하고, 날짜만의 효과는 T_new 없이 분리하지 않는다.

## 2. R2_FULL: 20,000개 전체 학습

### 설계

| 항목 | 값 | 근거 |
|---|---|---|
| 초기화 | D_new epoch 3 (`605bfa4f…`) | R2와 같다 |
| 학습 그룹 | 학습 split 18,000개(R2와 같은 그룹) + dev 2,000개 | |
| 업데이트 | **1,250** (20,000 ÷ effective batch 16) | 질의마다 한 번씩, R2와 같은 질의당 노출. 1,125로 두면 2,000개를 임의로 빼야 한다 |
| 학습 split 음성 | R2와 같다(RRF 캐시 + D_new 재마이닝 Top-10) | 같은 seed·epoch·query라 그룹 내용이 R2와 같다. 첨부 은행만 다르다(아래) |
| dev 음성 버킷 | 5-review Stage 1 RRF dev Top-200(`modernbert_dev_rrf_top200_20261125`)에서 자기 정답만 뺀 목록 | 학습 mining과 같은 검색 정책(epoch 5 dense + BM25, 상수 20). 정답이 포함된 1,876개는 음성 199개라 101~200 버킷이 99개에서 1개를 뽑는다 |
| dev hard negative | D_new e3 5-review 점수(`docexp_s2rrf_d_five`, `c3fcc7cd…`)에서 Stage 2 RRF 순서로 정답이 아닌 앞 50개 중 점수 Top-10 | 학습은 Stage 1 mining 앞 50개를 첨부 없이 in-sample로 채점했다. dev는 Stage 2 후보에서 첨부를 켠 out-of-sample 점수다. dev hard의 83.1%는 Stage 1 Top-50 안에 있다 |
| 첨부 은행 | 학습 + dev 20,000개 상품의 리뷰 | test 채점과 같은 은행. 학습 질의 그룹에서도 dev 상품이 음성으로 뽑히면 첨부가 붙는다 |
| LR·warmup·정밀도 | R2와 같다(5e-6, 5%, BF16, 2,048) | warmup은 비율이라 63 업데이트 |

dev가 학습에 들어가므로 R2_FULL의 dev 점수는 in-sample이다. dev로는 판정하지 않는다.

### 사전 등록 제출 규칙

- **F와 column norm T는 R2의 dev 점수로 적합한다(proxy).** R2_FULL과 같은 레시피를 18k로 학습한 out-of-sample 모델이다. `scripts/full_data_export.py`가 R2의 fit/assessment probe 점수(체크포인트 `f607d7e4…`)만 받아들이고 R2_FULL test 로짓에 적용한다. 공개 점수를 보고 다시 적합하지 않는다.
- 이 export에 R2 자신의 test 점수를 넣으면 기존 R2 Top-200 CSV 4개가, R3_RAW 점수를 넣으면 K5 Top-300 CSV 4개가 해시까지 같게 재현된다(2026-12-02 로컬 확인). 즉 바뀌는 것은 test 로짓뿐이다.
- **1차 비교 (Top-200, column norm + `ce_text_time_rrf`):** R2 0.84399 대비. F 출처가 같고 가중치만 다르다.
- **최종 교체 (Top-300):** 1차에서 **+0.20pp 이상**(0.84599 이상)일 때만 Top-300 CSV를 낸다. Top-300이 **K5 0.84570 + 0.20pp = 0.84770 이상**이면 최종 제출을 R2_FULL로 바꾼다. 아니면 K5를 유지한다.
- seed 반복이 없으므로 0.20pp는 통계적 기준이 아니라 지금까지의 checkpoint 간 차이(0.04~0.12pp)에서 정한 실용 기준이다.

## 3. AWS 실행 (SageMaker L4)

### 올릴 파일

- 새 코드 ZIP: 로컬에서 `.venv\Scripts\python.exe scripts/package_for_aws.py`로 만든다.
- `dist/r2_full_dev_inputs_20261202.tar.gz` (4.7 MB, SHA-256 `0ff29b24ec51312de6f3093d8a5932ceba7f4bb58afd647b922b1eed4bb5a0db`). dev 후보 ID·D_new dev 점수만 들어 있고 리뷰 본문은 없다.
- 기존 AWS 작업 폴더에 이미 있어야 하는 것: D_new 부모(`runs/docexp_d_new`), Step 1 train 점수(`runs/dnew_step1_train_e3_20261128_gpu12`), mining 캐시(`runs/modernbert_mine_titan`), 입력 tar 내용. R1~R3를 학습했던 폴더면 모두 있다.

### 명령

기존 프로젝트 루트(`20262R0136DATA30400`)에서 실행한다. 코드 ZIP은 상위 폴더에서 덮어쓴다.

```bash
set -e
set -o pipefail
cd 여기에_코드_ZIP과_tar를_올린_폴더    # 20262R0136DATA30400의 상위 폴더
unzip -o review_matching_code_여기에_실제_파일명.zip
cd 20262R0136DATA30400
tar -xzf ../r2_full_dev_inputs_20261202.tar.gz
sha256sum runs/docexp_s2rrf_d_five/scores.npz   # c3fcc7cd2f7d83f91ad0a95d07133e7012e6813da488e234f4cf0deb73194f50

# R2_FULL: 입력 검증 → 2업데이트 smoke → 본학습 (약 2.5~3시간)
bash scripts/dnew_continuation_aws.sh preflight R2_FULL
tmux new -s r2full
bash scripts/dnew_continuation_aws.sh all R2_FULL
```

preflight 출력의 `plan.groups`가 20000, `sources.full_data.updates`가 1250, `dev_gold_in_candidates`가 1876인지 확인한다. 결과 run은 `runs/dnew_e3_continuation_matched_R2_FULL`이다.

R2_FULL이 끝나면 같은 GPU에서 C_new를 학습한다. D_new 실측은 L4에서 epoch당 약 2.2시간(3 epoch 약 6.6시간)이었고, 첨부 토큰은 쌍당 평균 728개 중 65개(9%)뿐이라 C_new는 약 6시간으로 본다.

```bash
tmux new -s cnew
python -u scripts/modernbert_document_expansion.py train \
  --arm C_new --epochs 3 --device cuda:0 --precision bfloat16 --auto-microbatch --offline \
  --run-id docexp_c_new 2>&1 | tee -a runs/docexp_c_new.log
```

중단되면 같은 명령에 `--resume`을 붙인다(R2_FULL은 스크립트가 자동으로 붙인다). 전달용 tar:

```bash
tar -czf ../r2_full_checkpoint.tar.gz \
  runs/dnew_e3_continuation_matched_R2_FULL/execution.json \
  runs/dnew_e3_continuation_matched_R2_FULL/summary.json \
  runs/dnew_e3_continuation_matched_R2_FULL/epoch_01.pt
tar -czf ../docexp_c_new_checkpoints.tar.gz \
  runs/docexp_c_new/execution.json runs/docexp_c_new/summary.json \
  runs/docexp_c_new/epoch_01.pt runs/docexp_c_new/epoch_02.pt runs/docexp_c_new/epoch_03.pt
sha256sum ../r2_full_checkpoint.tar.gz ../docexp_c_new_checkpoints.tar.gz
```

## 4. TITAN 채점

새 코드 ZIP을 기존 Stage 2 작업 폴더에 덮어쓰고 체크포인트 tar를 프로젝트 루트에서 푼다. AWS가 출력한 SHA-256과 대조한다. GPU는 비어 있는 것만 노출한다(기존 관례는 물리 GPU 1·2).

**C_new dev 평가.** 기존 `evaluate`가 만든 D_new fit·assessment·5-review run을 재사용한다.

```bash
export CUDA_VISIBLE_DEVICES=1,2
export OFFLINE=1
bash scripts/docexp_stage2_titan.sh evaluate-c
```

결과는 `runs/docexp_s2rrf_assessment_cnew/summary.json`의 `rates["0.45"].comparisons.D_new_vs_C_new`와 `five_review.comparisons`에 있다. 정식 선택이 기존과 다른 D_new epoch을 고르면 스크립트가 멈춘다.

**C_new test (Top-200, Kaggle용).** `C_EPOCH`은 `runs/docexp_s2rrf_selection_cnew/summary.json`의 `selected_fused.C_new.epoch`다.

```bash
python -u scripts/modernbert_document_expansion.py score --kind test --train-run runs/docexp_c_new \
  --epoch "$C_EPOCH" --stage2-test-run runs/dnew_stage2_rrf_test_candidates \
  --score-gpus 0 1 --offline --run-id docexp_c_new_stage2_test
```

**R2_FULL test (Top-200과 201~300 tail).**

```bash
python -u scripts/modernbert_document_expansion.py score --kind test \
  --train-run runs/dnew_e3_continuation_matched_R2_FULL --epoch 1 \
  --stage2-test-run runs/dnew_stage2_rrf_test_candidates \
  --score-gpus 0 1 --offline --run-id dnew_e3_r2full_stage2_test
python -u scripts/stage2_test_expansion.py score --run-id dnew_e3_r2full_stage2_test_201_300 \
  --expansion runs/dnew_stage2_rrf_test_top300_20261129 \
  --base-candidates runs/dnew_stage2_rrf_test_candidates \
  --train-run runs/dnew_e3_continuation_matched_R2_FULL --epoch 1 --score-gpus 0 1
```

tail은 1차 비교가 통과한 뒤에만 채점해도 된다.

## 5. 로컬 CPU: 제출 CSV

TITAN의 score run(`execution.json`, `summary.json`, `scores.npz`)과 R2_FULL 학습 영수증(`execution.json`, `summary.json`)을 로컬 `runs/`로 가져온다.

**C_new**

```powershell
.venv\Scripts\python.exe scripts/modernbert_document_expansion.py submit --arm C_new --selection runs/docexp_s2rrf_selection_cnew --assessment runs/docexp_s2rrf_assessment_cnew --test-run runs/docexp_c_new_stage2_test --stage2-probe-run runs/docexp_s2rrf_probe_b0 --stage2-five-run runs/docexp_s2rrf_five_candidates_20261127 --stage2-test-run runs/dnew_stage2_rrf_test_candidates --run-id cnew_kaggle_top200
```

**R2_FULL Top-200 (1차 비교)**

```powershell
.venv\Scripts\python.exe scripts/full_data_export.py --run-id r2full_kaggle_top200_rrf --train-run runs/dnew_e3_continuation_matched_R2_FULL --base-candidates runs/dnew_stage2_rrf_test_candidates --base-scores runs/dnew_e3_r2full_stage2_test --fit-scores runs/dnew_e3_r12_stage2_dev_20261129_R2_fit --assessment-scores runs/dnew_e3_r12_stage2_dev_20261129_R2_assessment --stage2-probe-run runs/docexp_s2rrf_probe_b0 --stage2-five-run runs/docexp_s2rrf_five_candidates_20261127
```

**R2_FULL Top-300 (1차 통과 시)**: 위 명령에 `--expansion runs/dnew_stage2_rrf_test_top300_20261129 --tail-scores runs/dnew_e3_r2full_stage2_test_201_300`를 더하고 run ID를 `r2full_kaggle_top300_rrf`로 바꾼다.

제출 파일은 `column_norm_fusion.csv`다. 나머지 세 CSV는 ablation 기록용이다.

## 6. 보고서에 쓸 때

- C_new 결과는 "같은 초기화·학습량에서 첨부와 날짜를 함께 켠 효과"다. 기존 epoch 2(B0) 대비 D_new 향상에는 후보·epoch·길이 변화가 섞여 있다는 점을 함께 적는다.
- R2_FULL은 dev 판정이 없고, F를 R2로 대신 적합했다는 한계를 적는다. R2_FULL 로짓 척도가 R2와 다르면 F와 T가 최적이 아닐 수 있다.
- 두 실험 모두 seed 1개다.

## 구현 위치

- R2_FULL 그룹: [dnew_continuation.py](../src/review_matching/dnew_continuation.py)의 `full_data`, `dev_negatives`, `dev_hard_negatives`. 패딩 제거와 20k 첨부 은행은 [dnew_continuation_pairs.py](../src/review_matching/dnew_continuation_pairs.py). 설정은 [dnew_continuation_full.json](../configs/dnew_continuation_full.json). 기존 R1~R4 설정 해시는 바뀌지 않는다.
- proxy F export: [full_data_export.py](../src/review_matching/full_data_export.py).
- C_new TITAN 평가: [docexp_stage2_titan.sh](../scripts/docexp_stage2_titan.sh)의 `evaluate-c`.
- 테스트: [test_dnew_continuation.py](../tests/test_dnew_continuation.py).
