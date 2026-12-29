#!/usr/bin/env bash
# Four independent GPUs. A is sharded by repeat, B by policy.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
phase=${1:?probe/screen/eval}
spec=${2:?spec file}
out=${3:?output directory}
mkdir -p "$out"
pids=()
policies=(4b 4b-lora 8b 8b-lora)
for gpu in 0 1 2 3; do
    model=32b
    opts=(--shard "$gpu" --shards 4)
    if [[ "$phase" == eval ]]; then
        model=${policies[$gpu]}
        opts=()
    fi
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m tgte.solve "$phase" "$model" "$spec" "$out/$model" "${opts[@]}" > "$out/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
