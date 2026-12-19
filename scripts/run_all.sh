#!/usr/bin/env bash
# Rebuild the submission CSV.
#
#   bash scripts/run_all.sh            # quick (default): archived scores -> R2_FULL CSV -> boundary post-processing
#                                      #   -> the exact submitted CSV, CPU, minutes
#   bash scripts/run_all.sh rescore    # rescore the test candidates with the released R2_FULL checkpoint, GPU
#   bash scripts/run_all.sh full       # retrain every stage from the source data, several GPUs, days
#
# rescore and full end with the R2_FULL CSV (stage 13). The boundary post-processing (stage 14) reads
# archived QQ and same-leaf scores that were computed on the archived R2_FULL scores, so it runs in
# quick mode only.
#
# Environment variables:
#   STUDENT_ID   also write <STUDENT_ID>_final.csv next to submission.csv (the Kaggle file name)
#   RUN_ID       output folder under runs/ (default final_<mode>_<timestamp>; quick writes the
#                R2_FULL CSV to <RUN_ID>_r2full)
#   SCORE_GPUS   visible CUDA indices for ModernBERT scoring, e.g. "0 1" (default "0")
#   PYTHON_BIN   Python interpreter (default python)
#
# quick and rescore download the GitHub Release bundles they need (checksums verified, skipped once
# extracted). full needs only the source data and retrains everything; GPU training is not
# bit-identical across devices, so after each producing stage scripts/repin.py records the new
# artifact hashes in configs/ (the hash checks stay on). Its CSV is therefore new, not the submitted one.
# If a stage is interrupted, rerun that stage's command with --resume, then the remaining ones.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
py="${PYTHON_BIN:-python}"
mode="${1:-quick}"
run_id="${RUN_ID:-final_${mode}_$(date +%Y%m%d_%H%M%S)}"
read -r -a gpus <<< "${SCORE_GPUS:-0}"
final_args=(--run-id "$run_id")
if [[ -n "${STUDENT_ID:-}" ]]; then final_args+=(--student-id "$STUDENT_ID"); fi

case "$mode" in
  quick)
    "$py" scripts/00_release.py download replay
    "$py" scripts/13_final_submission.py replay --run-id "${run_id}_r2full"
    "$py" scripts/14_boundary_postprocess.py "${final_args[@]}"
    exit 0 ;;
  rescore)
    "$py" scripts/00_release.py download rescore
    "$py" scripts/13_final_submission.py rescore "${final_args[@]}" --score-gpus "${gpus[@]}"
    exit 0 ;;
  full) ;;
  *) echo "Usage: bash scripts/run_all.sh [quick|rescore|full]" >&2; exit 2 ;;
esac

# ---- full: every stage in dependency order. Run IDs are the ones named in configs/. ----
if [[ -e runs/dnew_e3_continuation_matched_R2_FULL ]]; then
  echo "runs/ already holds released or earlier artifacts; full retraining needs a fresh clone." >&2
  exit 1
fi
"$py" scripts/00_release.py download train   # source data and processed data, no run artifacts

# Stage 0: processed data (both copies are byte-identical; Stage 1 reads the Contriever copy).
# With the released data/processed present these calls verify it against the frozen hashes. To regenerate
# it from data/raw instead, delete data/processed first and use Python 3.12 with
# environment/requirements-preprocessing.txt (the output is checked byte for byte).
"$py" scripts/01_preprocess.py --download-tokenizer
"$py" scripts/01_preprocess.py --config configs/preprocessing_contriever.json --download-tokenizer

# Stage 1: BM25, Contriever MaxSim Stage 1 / Stage 2 (GPU), hybrid rankings.
"$py" scripts/02_bm25.py --datasets train_gold --full --run-id bm25_v3_fixed_20261104_full
"$py" scripts/03_stage1_contriever.py --run-id contriever_maxsim_chunk8_eval16 --until-epoch 8      # GPU
tar -czf runs/contriever_maxsim_chunk8_eval16_epoch8.tar.gz runs/contriever_maxsim_chunk8_eval16
"$py" scripts/repin.py stage1
# Stage 2 uses weights_epoch_04_q18000.pt; the run may be stopped once that file exists.
"$py" scripts/04_stage2_contriever.py --run-id contriever_stage2_round1                            # GPU
tar -czf runs/contriever_stage2_round1_stopped.tar.gz -C runs contriever_stage2_round1
"$py" scripts/repin.py stage2
"$py" scripts/05_hybrid_validation.py evaluate --run-id contriever_hybrid_validation_20261117 --with-lambdamart
"$py" scripts/06_hybrid_test.py fit
"$py" scripts/06_hybrid_test.py generate --run-id contriever_hybrid_kaggle_test_source_20261203   # GPU

# Stage 2: candidate snapshots, ModernBERT B0, overlap split, D_new, R2 / R2_FULL.
"$py" scripts/09_dnew.py prepare-stage1-dev --run-id modernbert_dev_rrf_top200_20261125
"$py" scripts/09_dnew.py prepare-stage2-five --run-id docexp_s2rrf_five_candidates_20261127
"$py" scripts/09_dnew.py prepare-stage2-test --run-id dnew_stage2_rrf_test_candidates \
  --test-source-run runs/contriever_hybrid_kaggle_test_source_20261203
"$py" scripts/07_modernbert_b0.py mine --run-id modernbert_mine_titan                               # GPU
"$py" scripts/07_modernbert_b0.py train --run-id modernbert_train_from_titan \
  --mining-run runs/modernbert_mine_titan                                                            # GPU
"$py" scripts/07_modernbert_b0.py score-overlap-probes --run-id modernbert_overlap_probe_epoch2_k200 \
  --train-run runs/modernbert_train_from_titan --epoch 2 --top-k 200                                 # GPU
"$py" scripts/07_modernbert_b0.py score-overlap-probes --run-id docexp_s2rrf_probe_b0 \
  --train-run runs/modernbert_train_from_titan --epoch 2 --top-k 200 \
  --stage2-rrf-config configs/contriever_stage2_rrf.json                                             # GPU
"$py" scripts/08_overlap_split.py --score-run runs/modernbert_overlap_probe_epoch2_k200 \
  --run-id modernbert_overlap_fusion_epoch2_k200
"$py" scripts/09_dnew.py train --run-id docexp_d_new --device cuda:0                                # GPU
"$py" scripts/repin.py dnew
"$py" scripts/09_dnew.py score --kind train --train-run runs/docexp_d_new --epoch 3 \
  --run-id dnew_step1_train_e3_20261128_gpu12 --score-gpus "${gpus[@]}"  # GPU
"$py" scripts/09_dnew.py score --kind five --train-run runs/docexp_d_new --epoch 3 \
  --stage2-probe-run runs/docexp_s2rrf_probe_b0 --stage2-five-run runs/docexp_s2rrf_five_candidates_20261127 \
  --run-id docexp_s2rrf_d_five --score-gpus "${gpus[@]}"  # GPU
"$py" scripts/repin.py dnew-five
"$py" scripts/10_continuation.py --arm R2 --run-id dnew_e3_continuation_matched_R2                   # GPU
"$py" scripts/repin.py r2 --run runs/dnew_e3_continuation_matched_R2
"$py" scripts/10_continuation.py --config configs/dnew_continuation_full.json --arm R2_FULL \
  --run-id dnew_e3_continuation_matched_R2_FULL                                                      # GPU
for half in fit assessment; do
  "$py" scripts/09_dnew.py score --kind probe --half "$half" --train-run runs/dnew_e3_continuation_matched_R2 \
    --epoch 1 --stage2-probe-run runs/docexp_s2rrf_probe_b0 \
    --stage2-five-run runs/docexp_s2rrf_five_candidates_20261127 \
    --run-id "dnew_e3_r12_stage2_dev_20261129_R2_$half" --score-gpus "${gpus[@]}"  # GPU
done

# Stage 3: fusion calibration on R2 dev scores, R2_FULL test scores (Top-500), final CSV.
"$py" scripts/11_calibration.py --run-id r2full_k10_fusion_calibration_20261203 \
  --stage2-probe-run runs/docexp_s2rrf_probe_b0 --stage2-five-run runs/docexp_s2rrf_five_candidates_20261127 \
  --fit-scores runs/dnew_e3_r12_stage2_dev_20261129_R2_fit \
  --assessment-scores runs/dnew_e3_r12_stage2_dev_20261129_R2_assessment
"$py" scripts/repin.py calibration
"$py" scripts/09_dnew.py score --kind test --train-run runs/dnew_e3_continuation_matched_R2_FULL --epoch 1 \
  --stage2-test-run runs/dnew_stage2_rrf_test_candidates --run-id dnew_e3_r2full_stage2_test --score-gpus "${gpus[@]}"  # GPU
"$py" scripts/12_test_top500.py prepare --run-id dnew_stage2_rrf_test_top500_20261203 --depth 500 \
  --base-candidates runs/dnew_stage2_rrf_test_candidates \
  --test-source-run runs/contriever_hybrid_kaggle_test_source_20261203
"$py" scripts/12_test_top500.py score --run-id dnew_e3_r2full_stage2_test_201_500 \
  --base-candidates runs/dnew_stage2_rrf_test_candidates --expansion runs/dnew_stage2_rrf_test_top500_20261203 \
  --train-run runs/dnew_e3_continuation_matched_R2_FULL --epoch 1 --score-gpus "${gpus[@]}"  # GPU
"$py" scripts/13_final_submission.py retrained "${final_args[@]}"
