#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
if (($# == 0)); then
    echo "Usage: CUDA_VISIBLE_DEVICES=<free GPUs> bash scripts/dnew_clean_teacher_titan.sh <logical GPU indices>" >&2
    exit 2
fi

run=${CLEAN_TEACHER_RUN_ID:-dnew_stage2_rrf_test_e3_clean_teacher}
resume=()
if [[ -f "runs/$run/execution.json" ]]; then
    resume=(--resume)
fi
offline=()
if [[ ${OFFLINE:-1} == 1 ]]; then
    offline=(--offline)
fi

"${PYTHON_BIN:-python}" -u scripts/modernbert_document_expansion.py score --kind test \
    --epoch 3 --train-run "${D_NEW_RUN:-runs/docexp_d_new}" \
    --stage2-test-run "${STAGE2_TEST_RUN:-runs/dnew_stage2_rrf_test_candidates}" \
    --clean-teacher-source-run "${TEST_SCORE_RUN:-runs/dnew_stage2_rrf_test_e3}" \
    --run-id "$run" --precision float32 --score-gpus "$@" \
    --cpu-threads "${CPU_THREADS:-4}" "${resume[@]}" "${offline[@]}"
