#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-}
if [[ "$mode" != prepare && "$mode" != evaluate && "$mode" != evaluate-c ]]; then
    echo "Usage: CUDA_VISIBLE_DEVICES=... bash scripts/docexp_stage2_titan.sh {prepare|evaluate|evaluate-c}" >&2
    exit 2
fi
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the available TITAN GPUs in scoring order}"

prefix=${RUN_PREFIX:-docexp_s2rrf}
policy=${S2_RRF_CONFIG:-configs/contriever_stage2_rrf.json}
five_run=${S2_FIVE_RUN:-runs/docexp_s2rrf_five_candidates_20261127}
probe_run="runs/${prefix}_probe_b0"
b0_run=${B0_RUN:-"$HOME/aiku/cont/modernbert_titan_zip/20262R0136DATA30400/runs/modernbert_train_from_titan"}
train_run=${D_NEW_RUN:-runs/docexp_d_new}
read -r -a devices <<< "${SCORE_GPUS:-0 1}"
if [[ ! -f "$five_run/summary.json" ]]; then
    echo "Missing the packaged Stage 2 five-review candidate snapshot: $five_run" >&2
    exit 1
fi

gpu_args=(--score-gpus "${devices[@]}" --precision float32)
expansion_args=(--stage2-rrf-config "$policy" --stage2-probe-run "$probe_run" --stage2-five-run "$five_run")
if [[ ${OFFLINE:-0} == 1 ]]; then
    gpu_args+=(--offline)
fi
if [[ -n ${SCORE_BATCH_SIZE:-} ]]; then
    gpu_args+=(--batch-size "$SCORE_BATCH_SIZE")
fi

score() {
    local run_id=$1 entry_point=$2
    shift 2
    if [[ -f "runs/$run_id/summary.json" ]]; then
        return
    fi
    local resume=()
    if [[ -f "runs/$run_id/execution.json" ]]; then
        resume=(--resume)
    fi
    python -u "$entry_point" "$@" --run-id "$run_id" "${resume[@]}" 2>&1 | tee -a "runs/$run_id.log"
}

eval_step() {
    local run_id=$1
    shift
    if [[ -f "runs/$run_id/summary.json" ]]; then
        return
    fi
    local resume=()
    if [[ -f "runs/$run_id/execution.json" ]]; then
        resume=(--resume)
    fi
    python -u scripts/modernbert_document_expansion.py "$@" --run-id "$run_id" "${resume[@]}"
}

prepare() {
    score "${prefix}_probe_b0" scripts/modernbert_finetune.py score-overlap-probes \
        --train-run "$b0_run" --epoch 2 --device "cuda:${devices[0]}" \
        --stage2-rrf-config "$policy" "${gpu_args[@]}"
    score "${prefix}_b0_five" scripts/modernbert_document_expansion.py score --kind five \
        --train-run "$b0_run" --epoch 2 "${gpu_args[@]}" "${expansion_args[@]}"
}

if [[ "$mode" == prepare ]]; then
    prepare
    exit 0
fi

completed_epochs() {
    python - "$1" "$2" <<'PY'
import json
from pathlib import Path
import sys

path, arm = Path(sys.argv[1]), sys.argv[2]
execution = json.loads((path / "execution.json").read_text())
summary = json.loads((path / "summary.json").read_text())
epochs = [row["epoch"] for row in summary["epochs"]]
if (execution["arm"] != arm or execution["smoke"]
        or epochs != list(range(1, execution["training"]["epochs"] + 1))):
    raise SystemExit(f"Provide a completed {arm} AWS training run")
print(*epochs[1:])
PY
}

if [[ "$mode" == evaluate-c ]]; then
    # Matched control: same Stage 2 RRF dev candidates, formal C_new + D_new selection.
    # Reuses the D_new fit/assessment/five-review runs that `evaluate` already produced.
    c_run=${C_NEW_RUN:-runs/docexp_c_new}
    read -r -a c_epochs <<< "$(completed_epochs "$c_run" C_new)"
    read -r -a d_epochs <<< "$(completed_epochs "$train_run" D_new)"
    fit_args=()
    for epoch in "${d_epochs[@]}"; do
        if [[ ! -f "runs/${prefix}_d_fit_e${epoch}/summary.json" ]]; then
            echo "Run evaluate first: missing runs/${prefix}_d_fit_e${epoch}" >&2
            exit 1
        fi
        fit_args+=(--fit-run "runs/${prefix}_d_fit_e${epoch}")
    done
    for epoch in "${c_epochs[@]}"; do
        run="${prefix}_c_fit_e${epoch}"
        score "$run" scripts/modernbert_document_expansion.py score --kind probe --half fit \
            --train-run "$c_run" --epoch "$epoch" "${gpu_args[@]}" "${expansion_args[@]}"
        fit_args+=(--fit-run "runs/$run")
    done
    selection="${prefix}_selection_cnew"
    eval_step "$selection" select "${fit_args[@]}" "${expansion_args[@]}"
    read -r c_epoch d_epoch < <(python -c 'import json, sys; s = json.load(open(sys.argv[1]))["selected_fused"]; print(s["C_new"]["epoch"], s["D_new"]["epoch"])' \
        "runs/$selection/summary.json")
    d_selected=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected_fused"]["D_new"]["epoch"])' \
        "runs/${prefix}_selection/summary.json")
    if [[ "$d_epoch" != "$d_selected" ]]; then
        echo "Formal selection picked D_new epoch $d_epoch, but the existing D_new assessment is epoch $d_selected" >&2
        exit 1
    fi
    score "${prefix}_c_assess" scripts/modernbert_document_expansion.py score --kind probe --half assessment \
        --train-run "$c_run" --epoch "$c_epoch" "${gpu_args[@]}" "${expansion_args[@]}"
    score "${prefix}_c_five" scripts/modernbert_document_expansion.py score --kind five \
        --train-run "$c_run" --epoch "$c_epoch" "${gpu_args[@]}" "${expansion_args[@]}"
    eval_step "${prefix}_assessment_cnew" assess --selection "runs/$selection" \
        --assessment-run "C_new=runs/${prefix}_c_assess" --assessment-run "D_new=runs/${prefix}_d_assess" \
        --five-run "B0=runs/${prefix}_b0_five" --five-run "C_new=runs/${prefix}_c_five" \
        --five-run "D_new=runs/${prefix}_d_five" "${expansion_args[@]}"
    echo "C_new epoch $c_epoch; matched assessment: runs/${prefix}_assessment_cnew/summary.json"
    exit 0
fi

epoch_list=$(python - "$train_run" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
with (path / "execution.json").open() as stream:
    execution = json.load(stream)
with (path / "summary.json").open() as stream:
    summary = json.load(stream)
epochs = [row["epoch"] for row in summary["epochs"]]
if (execution["arm"] != "D_new" or execution["smoke"]
        or epochs != list(range(1, execution["training"]["epochs"] + 1))):
    raise SystemExit("Provide a completed D_new AWS training run")
print(*epochs[1:])
PY
)
read -r -a epochs <<< "$epoch_list"
prepare
fit_args=()
for epoch in "${epochs[@]}"; do
    run="${prefix}_d_fit_e${epoch}"
    score "$run" scripts/modernbert_document_expansion.py score --kind probe --half fit \
        --train-run "$train_run" --epoch "$epoch" "${gpu_args[@]}" "${expansion_args[@]}"
    fit_args+=(--fit-run "runs/$run")
done

selection="${prefix}_selection"
eval_step "$selection" select --d-only "${fit_args[@]}" "${expansion_args[@]}"
epoch=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected_fused"]["D_new"]["epoch"])' \
    "runs/$selection/summary.json")

score "${prefix}_d_assess" scripts/modernbert_document_expansion.py score --kind probe --half assessment \
    --train-run "$train_run" --epoch "$epoch" "${gpu_args[@]}" "${expansion_args[@]}"
score "${prefix}_d_five" scripts/modernbert_document_expansion.py score --kind five \
    --train-run "$train_run" --epoch "$epoch" "${gpu_args[@]}" "${expansion_args[@]}"
eval_step "${prefix}_assessment" assess --selection "runs/$selection" \
    --assessment-run "D_new=runs/${prefix}_d_assess" \
    --five-run "B0=runs/${prefix}_b0_five" --five-run "D_new=runs/${prefix}_d_five" "${expansion_args[@]}"
echo "Dev assessment: runs/${prefix}_assessment/summary.json"
