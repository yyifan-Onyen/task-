#!/usr/bin/env bash
# Shard full, deterministic batches across the four A100s.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
name=${1:?name of frozen experiment}
policy=${2:?model}
shift 2
out="runs/linktask/$name/$policy"
mkdir -p "$out"
pids=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m tgte.link_run "$name" "$policy" \
        --shard "$gpu" --shards 4 "$@" >"$out/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
