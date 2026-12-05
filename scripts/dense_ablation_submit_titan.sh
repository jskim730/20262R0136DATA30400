#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
export TZ=Asia/Seoul HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

phase=$1
case "$phase" in
    smoke|full|resume) ;;
    *) exit 2 ;;
esac

gpu_uuid() {
    nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader
}

check_idle() {
    local index=$1 uuid=$2 apps memory
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
    memory=$(nvidia-smi -i "$index" --query-gpu=memory.used --format=csv,noheader,nounits)
    if grep -Fxq "$uuid" <<< "$apps" || (( memory > 16 )); then
        printf 'GPU %s (%s) is occupied (%s MiB)\n' "$index" "$uuid" "$memory" >&2
        return 1
    fi
}

if [[ $2 == pair ]]; then
    suffix=
    if [[ $phase == smoke ]]; then suffix=-smoke; fi
    for arm in a b; do
        if tmux has-session -t "=dense-abl-kaggle-$arm$suffix" 2>/dev/null; then
            printf 'Session already exists for %s\n' "$arm" >&2
            exit 1
        fi
    done
    check_idle 1 "$(gpu_uuid 1)"
    check_idle 2 "$(gpu_uuid 2)"
    for arm in a b; do
        tmux new-session -d -s "dense-abl-kaggle-$arm$suffix" bash scripts/dense_ablation_submit_titan.sh "$phase" "$arm"
    done
    exit 0
fi

case "$2" in
    a) index=1; arm=nocat ;;
    b) index=2; arm=pooled ;;
    *) exit 2 ;;
esac
source_run="training_runs/contriever_abl_${arm}_e5_20261204"
checkpoint=$(awk -v path="$source_run/epoch_05.pt" '$2 == path {print $1}' inputs/checkpoints.sha256)
[[ $checkpoint =~ ^[0-9a-f]{64}$ ]]
run="contriever_abl_${arm}_e5_kaggle_20261205"
options=()
if [[ $phase == smoke ]]; then
    run+="_gpu_smoke"
    options+=(--smoke)
elif [[ $phase == resume ]]; then
    options+=(--resume)
fi
log="logs/$run.log"
if [[ $phase != resume ]]; then test ! -e "$log"; fi
exec > >(tee -a "$log") 2>&1
start=$(date -Is)
SECONDS=0
finish() {
    local status=$? ended
    ended=$(date -Is)
    printf 'END %s status=%s seconds=%s\n' "$ended" "$status" "$SECONDS"
    printf '{"started":"%s","ended":"%s","exit_status":%s,"elapsed_seconds":%s}\n' \
        "$start" "$ended" "$status" "$SECONDS" > "logs/$run.$phase.status.tmp"
    mv -- "logs/$run.$phase.status.tmp" "logs/$run.$phase.status.json"
}
trap finish EXIT
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate contriever-maxsim
set -u
uuid=$(gpu_uuid "$index")
check_idle "$index" "$uuid"
export CUDA_VISIBLE_DEVICES="$uuid"
printf 'START %s physical_gpu=%s uuid=%s\n' "$start" "$index" "$uuid"
python -u scripts/dense_ablation_submission.py --arm "$arm" --training-run "$source_run" \
    --checkpoint-sha256 "$checkpoint" --run-id "$run" --device cuda:0 --catalog-device gpu "${options[@]}"
