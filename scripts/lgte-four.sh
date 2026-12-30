#!/usr/bin/env bash
# Run a stage on all four cards. Workers share the remaining pilot batches.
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
        if [[ "$phase" == pilot ]]; then
            if [[ "${LGTE_OVERLAP:-0}" == 1 ]]; then
                if ((gpu < 2)); then
                    if ((gpu == 1)); then policy=8b-lora; fi
                    while [[ $(find "runs/lgte/extract/$policy" -name "*.npz" 2>/dev/null | wc -l) -lt 120 ]]; do sleep 2; done
                fi
                while (( $(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) > 400 )); do sleep 2; done
            fi
            if ((gpu == 1 || gpu == 2)); then
                .venv/bin/python -m tgte.lgte_run 4b-lora
            fi
            .venv/bin/python -m tgte.lgte_run 8b-lora
        elif [[ "$phase" == extract ]]; then
            .venv/bin/python -m tgte.lgte_extract "$policy" "${args[@]}"
        elif [[ "$phase" == screen ]]; then
            .venv/bin/python -m tgte.solve screen "$policy" "results/lgte/screen.json" "$out/$policy" "${args[@]}"
        else
            exit 2
        fi
    ) > "$out/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
