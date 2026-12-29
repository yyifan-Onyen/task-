#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
out=${1:-runs/tgte/alfworld}
mkdir -p "$out"
policies=(4b 4b-lora 8b 8b-lora)
pids=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m tgte.transfer "$out" --policy "${policies[$gpu]}" > "$out/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if (( rc )); then exit "$rc"; fi
.venv/bin/python -m tgte.transfer "$out"
