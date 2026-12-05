#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-}
case "$mode" in
    all|preflight|smoke|train) ;;
    *) echo "Usage: bash scripts/dnew_continuation_aws.sh {all|preflight|smoke|train} [R1 R2 R3_RAW R3 R4 R2_FULL]" >&2; exit 2 ;;
esac
shift
if (($# == 0)); then
    set -- R1 R2 R3_RAW R3
fi
for arm in "$@"; do
    case "$arm" in R1|R2|R3_RAW|R3|R4|R2_FULL) ;; *) echo "Unknown arm: $arm" >&2; exit 2 ;; esac
done

python_bin=${PYTHON_BIN:-python}
args=(--cpu-threads "${CPU_THREADS:-4}")
# R2_FULL reads the full_data block; the matched arms keep their original config hash.
arm_config() {
    if [[ $1 == R2_FULL ]]; then
        echo "${FULL_CONTINUATION_CONFIG:-configs/dnew_continuation_full.json}"
    else
        echo "${CONTINUATION_CONFIG:-configs/dnew_continuation.json}"
    fi
}
if [[ -n ${TRAIN_SCORE_RUN:-} ]]; then
    args+=(--train-score-run "$TRAIN_SCORE_RUN")
fi
if [[ -n ${D_NEW_RUN:-} ]]; then
    args+=(--parent-run "$D_NEW_RUN")
fi
if [[ -n ${MINING_RUN:-} ]]; then
    args+=(--mining-run "$MINING_RUN")
fi
if [[ -n ${CLEAN_TEACHER_RUN:-} ]]; then
    args+=(--clean-teacher-run "$CLEAN_TEACHER_RUN")
fi
if [[ ${OFFLINE:-1} == 1 ]]; then
    args+=(--offline)
fi

# Verify all requested arms before using the GPU for any of them.
for arm in "$@"; do
    "$python_bin" -u scripts/dnew_continuation.py --config "$(arm_config "$arm")" "${args[@]}" --arm "$arm" --preflight
done
if [[ "$mode" == preflight ]]; then
    exit 0
fi

device=${DEVICE:-cuda:0}
"$python_bin" - "$device" <<'PY'
import sys
import torch

device = torch.device(sys.argv[1])
if device.type != "cuda" or not torch.cuda.is_available():
    raise SystemExit("Select an available CUDA device")
torch.cuda.set_device(device)
if not torch.cuda.is_bf16_supported():
    raise SystemExit("The selected AWS GPU does not support BF16")
print(torch.__version__, torch.cuda.get_device_name(device), flush=True)
PY

prefix=${RUN_PREFIX:-dnew_e3_continuation_matched}
mkdir -p runs
run_phase() {
    local phase=$1 arm run
    local -a mode_args
    shift
    for arm in "$@"; do
        run="${prefix}_${arm}"
        mode_args=()
        if [[ "$phase" == smoke ]]; then
            run="${run}_smoke"
            mode_args+=(--smoke)
        fi
        if [[ -f "runs/$run/execution.json" ]]; then
            mode_args+=(--resume)
        fi
        "$python_bin" -u scripts/dnew_continuation.py --config "$(arm_config "$arm")" "${args[@]}" --arm "$arm" \
            --device "$device" --run-id "$run" "${mode_args[@]}" 2>&1 | tee -a "runs/$run.log"
    done
}

if [[ "$mode" == all ]]; then
    run_phase smoke "$@"
    run_phase train "$@"
else
    run_phase "$mode" "$@"
fi
