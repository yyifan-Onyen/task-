#!/usr/bin/env bash
# First distribute policies, then share remaining work on the largest model.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
name=${1:?name of frozen experiment}
shift
policies=(4b 8b-lora 32b granite)
out="runs/linktask/$name"
mkdir -p "$out"
pids=()
for gpu in 0 1 2 3; do
    (
        # Allow a following stage to overlap the last screening shard.
        if [[ "${LINK_WAIT_IDLE:-0}" == 1 ]]; then
            while (( $(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) > 400 )); do
                sleep 5
            done
        fi
        export CUDA_VISIBLE_DEVICES="$gpu"
        model=${policies[$gpu]}
        .venv/bin/python -m tgte.link_run "$name" "$model" "$@"
        if [[ "$model" != 32b ]]; then
            .venv/bin/python -m tgte.link_run "$name" 32b "$@"
        fi
    ) > "$out/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
