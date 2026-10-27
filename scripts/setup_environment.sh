#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python}"
cd "$project_root"
"$python_bin" scripts/check_environment.py --output environment/runtime.local.json
printf '%s\n' 'Environment inspection completed. Package installation is intentionally not configured yet.'
printf '%s\n' 'Inspect the SageMaker kernel first; record compatible dependencies under environment/ before installing.'
