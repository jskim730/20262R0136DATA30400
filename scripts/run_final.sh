#!/usr/bin/env bash
# bash scripts/run_final.sh [replay|rescore|retrained] ...   stage 13 (R2_FULL CSV)
# bash scripts/run_final.sh boundary ...                      stage 14 (boundary post-processing)
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == boundary ]]; then
  shift
  exec "${PYTHON_BIN:-python}" "$project_root/scripts/14_boundary_postprocess.py" "$@"
fi
exec "${PYTHON_BIN:-python}" "$project_root/scripts/13_final_submission.py" "$@"
