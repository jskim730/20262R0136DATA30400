# D_new AWS 이어 학습

[D_new 후속 실험 설계](D_new_후속_실험설계.md)의 Step 2를 실행한다. 기본 순서는 `R1 → R2 → R3_RAW → R3`이고, 실험별 결과는 `runs/`에 저장된다.

| 실험 | 그룹 구성 | 비교 |
|---|---|---|
| R1 | 기존 D_new 지도 그룹 18,000개 | D_new epoch 3 → R1 |
| R2 | D_new로 재채점한 오답 상위 10개에서 첫 음성 구간을 뽑는 지도 그룹 18,000개 | R1 → R2 |
| R3_RAW | R2 지도 그룹 13,500개와 raw 교사로부터 증류하는 test 그룹 4,500개 | R2 → R3_RAW |
| R3 | R3_RAW와 같은 그룹에 column norm 교사를 적용 | R3_RAW → R3 |

모두 D_new epoch 3의 모델 가중치에서 시작하고 AdamW·스케줄러를 새로 만든다. 실험마다 1,125 업데이트, 18,000그룹, 144,000쌍을 쓴다. BF16, 최대 2,048 토큰, microbatch 1, effective batch 16, LR 5e-6이다. seed 42와 기존 리뷰·첨부 추첨을 유지하고 sampling epoch 4를 쓴다.

R2의 다른 음성 구간은 R1과 같은 난수로 추첨한다. 뽑힌 음성이 재마이닝한 음성과 충돌하면 그 음성만 원래 구간 안에서 교체한다. 선택 실험 R4는 명시적으로 지정해 실행할 수 있다. R4에서 RRF Top-500 역색인까지 써도 혼동 질의 7개를 확보할 수 없는 상품은 조건을 충족하는 다른 학습 상품으로 교체하며, 교체 개수와 RRF fallback 쌍 수를 실행 영수증에 남긴다.

두 증류 팔에서는 교사와 학생 모두 18,000개 학습 상품의 리뷰만 참조한다. 교사 점수에서 dev 상품이 후보인 쌍을 첨부 없이 다시 채점해 교체하고, 교체된 전체 행렬을 기준으로 열 정규화를 새로 계산한다. 두 팔은 열 정규화 순서에서 동일한 후보를 추첨하고, 질의·지도 그룹·첨부 묶음도 공유한다. 교사 목표는 R3_RAW가 `s/T`, R3가 `s/T - 2·penalty`다. 양쪽 모두 학생은 `s_student/T`를 사용한다. 실행 영수증의 `test_group_candidates_sha256`과 test 질의 목록으로 입력의 일치를 확인할 수 있다.

## 1. Step 1 산출물과 교사 입력 준비

Step 1 산출물은 이미 `dist/dnew_step1_train_e3_20261128_gpu12.tar.gz`로 전달할 수 있다. `dist/dnew_continuation_teacher_20261128.zip`에는 기존 테스트 후보와 원본 D_new 점수가 있다. 이 ZIP을 최신 코드가 설치된 TITAN 프로젝트 루트에 풀고, D_new epoch 3 체크포인트를 연결한 뒤 빈 GPU를 지정한다. 현재 후보에서 재채점 대상은 **150,930쌍**이다. 아래는 물리 GPU 1·2가 비어 있는 경우다.

```bash
unzip -nq /absolute/path/to/dnew_continuation_teacher_20261128.zip -d .
export CUDA_VISIBLE_DEVICES=1,2
bash scripts/dnew_clean_teacher_titan.sh 0 1

CLEAN_RUN=runs/dnew_stage2_rrf_test_e3_clean_teacher
tar -czf "$HOME/dnew_clean_teacher.tar.gz" \
  "$CLEAN_RUN/execution.json" "$CLEAN_RUN/summary.json" "$CLEAN_RUN/scores.npz"
sha256sum "$HOME/dnew_clean_teacher.tar.gz"
```

## 2. AWS SageMaker 프로젝트에 입력 연결

이전 D_new를 학습한 **AWS 프로젝트 루트**를 쓴다. 최신 코드 ZIP, 원본 교사 ZIP, Step 1 tar, 정리된 교사 tar를 AWS에 올린 뒤 아래 경로를 실제 위치로 바꾼다. Step 1 tar는 로컬의 `.sha256`, 정리된 교사 tar는 TITAN에서 출력한 SHA-256과 대조한다.

```bash
CODE_ZIP=/absolute/path/to/review_matching_code.zip
TEACHER_ZIP=/absolute/path/to/dnew_continuation_teacher_20261128.zip
TITAN_TAR=/absolute/path/to/dnew_step1_train_e3_20261128_gpu12.tar.gz
CLEAN_TAR=/absolute/path/to/dnew_clean_teacher.tar.gz

STAGE=$(mktemp -d)
unzip -q "$CODE_ZIP" -d "$STAGE"
cp -a "$STAGE/20262R0136DATA30400/." .
unzip -nq "$TEACHER_ZIP" -d .
sha256sum "$TITAN_TAR" "$CLEAN_TAR"
tar --skip-old-files -xf "$TITAN_TAR"
tar --skip-old-files -xf "$CLEAN_TAR"
```

새 AWS 프로젝트라면 [D_new 실행 문서](ModernBERT_문서확장_실행.md)의 `modernbert_aws_inputs.tar.gz`, `modernbert_mine_titan_transfer.tar`, 환경 준비 단계를 적용한다. 부모 run에는 `execution.json`, `summary.json`, `epoch_03.pt`가 필요하다. 기존 경로가 다르면 `D_NEW_RUN`, `MINING_RUN`, `TRAIN_SCORE_RUN`, `CLEAN_TEACHER_RUN` 환경변수로 지정한다. 모델 캐시가 준비된 기존 환경에서는 기본 오프라인 설정을 사용한다. 빈 모델 캐시를 처음 채울 때는 `OFFLINE=0`을 지정한다.

```bash
nvidia-smi
df -h .
```

첫 GPU 실행 전에 런처가 부모 checkpoint와 Step 1 산출물을 검사한다. 두 증류 팔은 같은 Stage 2 RRF test 후보와 [19858, 200] 교사 점수를 사용한다. 교사 입력 검사에는 원본 score SHA-256, dev 후보 교체 마스크와 쌍 수, 바깥 점수의 일치가 포함된다. 교사 채점이 중단되면 동일 GPU 순서와 설정으로 TITAN 명령을 다시 실행한다.

Smoke와 본학습 8개 run은 각각 가중치와 재개용 옵티마이저 체크포인트를 저장한다. 기존 D_new 체크포인트 크기와 임시 저장 공간을 기준으로 약 20 GiB의 추가 여유 공간을 예상한다.

## 3. AWS L4 smoke 및 본학습

AWS 터미널에서 GPU에 다른 프로세스가 없는 것을 확인한 뒤 tmux 세션을 연다.

```bash
tmux new -s dnew4
```

같은 프로젝트 루트와 Python 환경에서 실행한다.

```bash
bash scripts/dnew_continuation_aws.sh all
```

Smoke는 2,048토큰까지 패딩한 입력으로 실험별 2업데이트를 수행한다. 모든 smoke가 통과하면 본학습은 `R1 → R2 → R3_RAW → R3` 순서로 실행한다. 로그에 유한한 loss와 encoder/head gradient가 있는지, 각 `*_smoke/summary.json`에 `steps=2`가 있는지 확인할 수 있다. tmux 세션은 `Ctrl+B`를 누른 뒤 `D`로 분리한다.

```bash
tmux attach -t dnew4
tail -n 20 runs/dnew_e3_continuation_matched_{R1,R2,R3_RAW,R3}.log 2>/dev/null
```

중단 후에는 같은 환경에서 같은 명령을 다시 실행한다. 영수증이 있는 실험은 `last.pt`에서 옵티마이저·스케줄러·난수 상태를 복원한다. 완료된 실험은 영수증과 체크포인트를 검증한 뒤 넘어간다. 일부 실험만 실행하려면 `bash scripts/dnew_continuation_aws.sh all R1 R2`처럼 뒤에 실험 이름을 붙인다. 설정을 변경해 별도 비교를 할 경우 새 `RUN_PREFIX`를 사용한다.

완료 판정은 각 본학습 폴더의 `summary.json`에서 `steps=1125`, `epoch_01.pt` 해시, 그룹별 쌍 수를 확인한다. 아래 예시로 완료된 실험별 체크포인트와 영수증을 TITAN 평가용으로 전달할 수 있다.

```bash
ARM=R1
ARM_RUN="runs/dnew_e3_continuation_matched_$ARM"
tar -cf "$HOME/dnew_e3_continuation_matched_$ARM.tar" \
  "$ARM_RUN/execution.json" "$ARM_RUN/summary.json" "$ARM_RUN/epoch_01.pt"
sha256sum "$HOME/dnew_e3_continuation_matched_$ARM.tar"
```

TITAN 채점에는 기존 `scripts/modernbert_document_expansion.py score`에서 `--train-run "$ARM_RUN" --epoch 1`을 지정한다. 평가 후보, GPU 및 정밀도는 기존 D_new 채점과 맞춘다. [기존 TITAN 채점 명령](ModernBERT_문서확장_실행.md)
