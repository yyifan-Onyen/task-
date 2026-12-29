#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
out=${1:-runs/tgte/pilot}
mkdir -p "$out"
pids=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m tgte.evolve configs/pilot.json "$out" --gpu "$gpu" > "$out/author$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if (( rc )); then exit "$rc"; fi
.venv/bin/python -m tgte.evolve configs/pilot.json "$out"
.venv/bin/python -m tgte.study configs/pilot.json "$out"
bash scripts/four.sh eval "$out/frozen.json" "$out/eval"
