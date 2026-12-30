#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
mkdir -p runs/lete/logs
stage=${1:-table}
pids=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        if ((gpu<2)); then .venv/bin/python -m tgte.lete_solve "$stage" 4b; fi
        .venv/bin/python -m tgte.lete_solve "$stage" 8b
    ) >>"runs/lete/logs/$stage-$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
