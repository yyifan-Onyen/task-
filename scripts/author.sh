#!/usr/bin/env bash
# Run only after all parent probes have passed validation.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
out=${1:-runs/tgte/expanded}
mkdir -p "$out"
.venv/bin/python -m tgte.expanded verify --folder "$out" > "$out/verify.log" 2>&1 &
verify=$!
rc=0
pids=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m tgte.expanded author --folder "$out" --shard "$gpu" > "$out/author$gpu.log" 2>&1 &
    pids+=("$!")
done
wait "$verify" || rc=1
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
