#!/usr/bin/env bash
# Two replicas of each frozen policy, disjoint repeats and deterministic per-action seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
phase=${1:?screen, pilot or extract}
out="runs/lgte/$phase"
mkdir -p "$out"
pids=()
for gpu in 0 1 2 3; do
    policy=4b-lora
    if ((gpu >= 2)); then policy=8b-lora; fi
    args=(--shard "$((gpu%2))" --shards 2)
    (
        export CUDA_VISIBLE_DEVICES="$gpu"
        if [[ "$phase" == extract ]]; then
            .venv/bin/python -m tgte.lgte_extract "$policy" "${args[@]}"
        else
            mode=eval
            if [[ "$phase" == screen ]]; then mode=screen; fi
            .venv/bin/python -m tgte.solve "$mode" "$policy" "results/lgte/$phase.json" "$out/$policy" "${args[@]}"
        fi
    ) > "$out/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
