#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
export TZ=Asia/Seoul HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

baseline="$HOME/aiku/cont/contriever_maxsim"
reference=runs/dense_ablation_reference_20261204

activate() {
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
    conda activate contriever-maxsim
    set -u
}

gpu_uuid() {
    nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader
}

check_idle() {
    local index=$1 uuid=$2 apps usage
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
    usage=$(nvidia-smi -i "$index" --query-gpu=memory.used --format=csv,noheader,nounits)
    if grep -Fxq "$uuid" <<< "$apps" || (( usage > 16 )); then
        printf 'GPU %s (%s) is in use, memory %s MiB\n' "$index" "$uuid" "$usage" >&2
        return 1
    fi
}

if [[ $1 == prepare ]]; then
    activate
    mkdir -p data cache runs "$reference"
    for entry in data/raw data/processed data/source_manifest.json reference cache/huggingface \
        runs/bm25_v3_fixed_20261104_full; do
        test -e "$baseline/$entry"
        ln -s "$baseline/$entry" "$entry"
    done
    manifest_sha=ed057f0086d39b4547c48a8539d7773b381ee8c7b6f1657c4f98ed74565a5a69
    archive_sha=58add8501b1487c5dd12c59eb1e55119ef37de308eb6ff3585fc4150e3bd8b57
    archive="$baseline/contriever_maxsim_chunk8_eval16_epoch8.tar.gz"
    printf '%s  %s\n%s  %s\n' "$manifest_sha" data/source_manifest.json "$archive_sha" "$archive" | sha256sum -c -
    prefix=runs/contriever_maxsim_chunk8_eval16
    tar -xzf "$archive" -C "$reference" --strip-components=2 \
        "$prefix/config.json" "$prefix/inputs.json" "$prefix/frozen.npz"
    printf '16f31ef714ad9897e440ecf4d08e093d39900ca808e4e7775fa17362b856f3dd  %s/frozen.npz\n' "$reference" | sha256sum -c -
    PYTHONPATH=src python -c 'from review_matching.preprocessing import verify_originals; print("Verified originals:", verify_originals())'
    python -c 'import torch; assert torch.__version__ == "2.7.1+cu118", torch.__version__; print(torch.__version__)'
    sha256sum dist/dense_ablation_20261204.zip logs/dense_ablation_titan.sh > logs/deployment.sha256
    exit 0
fi

phase=$1
case "$phase" in
    smoke|full|resume) ;;
    *) exit 2 ;;
esac

if [[ $2 == pair ]]; then
    for arm in a b; do
        session="dense-abl-$arm"
        [[ $phase != smoke ]] || session+="-smoke"
        if tmux has-session -t "=$session" 2>/dev/null; then
            printf 'Session already exists: %s\n' "$session" >&2
            exit 1
        fi
    done
    check_idle 1 "$(gpu_uuid 1)"
    check_idle 2 "$(gpu_uuid 2)"
    tmux new-session -d -s "dense-abl-a$([[ $phase != smoke ]] || printf '%s' -smoke)" \
        bash logs/dense_ablation_titan.sh "$phase" a
    tmux new-session -d -s "dense-abl-b$([[ $phase != smoke ]] || printf '%s' -smoke)" \
        bash logs/dense_ablation_titan.sh "$phase" b
    exit 0
fi

case "$2" in
    a) index=1; arm=nocat ;;
    b) index=2; arm=pooled ;;
    *) exit 2 ;;
esac
run_id="contriever_abl_${arm}_e5_20261204"
options=(--until-epoch 5 --frozen-from "$reference")
if [[ $phase == smoke ]]; then
    run_id="contriever_abl_${arm}_titan_smoke_20261204"
    options=(--smoke)
fi
if [[ $phase == resume ]]; then
    options+=(--resume)
fi
log="logs/$run_id.log"
if [[ $phase != resume ]]; then
    test ! -e "$log"
fi

exec > >(tee -a "$log") 2>&1
started=$(date -Is)
SECONDS=0
finish() {
    local result=$?
    local ended
    ended=$(date -Is)
    printf 'END %s status=%s elapsed_seconds=%s\n' "$ended" "$result" "$SECONDS"
    printf '{"started":"%s","ended":"%s","exit_status":%s,"elapsed_seconds":%s}\n' \
        "$started" "$ended" "$result" "$SECONDS" > "logs/$run_id.$phase.status.tmp"
    mv -- "logs/$run_id.$phase.status.tmp" "logs/$run_id.$phase.status.json"
}
trap finish EXIT
activate
uuid=$(gpu_uuid "$index")
check_idle "$index" "$uuid"
if [[ $phase != smoke ]]; then
    for name in nocat pooled; do
        grep -Fq '"exit_status":0' "logs/contriever_abl_${name}_titan_smoke_20261204.smoke.status.json"
    done
fi
export CUDA_VISIBLE_DEVICES="$uuid"
printf 'START %s GPU=%s UUID=%s phase=%s\n' "$started" "$index" "$uuid" "$phase"
python -u scripts/contriever_maxsim_server.py --config "configs/contriever_abl_$arm.json" \
    --run-id "$run_id" --device cuda:0 --catalog-device gpu "${options[@]}"
