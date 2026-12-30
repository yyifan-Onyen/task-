#!/usr/bin/env bash
# A shared queue per model. The same driver also resumes missed blocks after a failure.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
env_name=$1
shift
stage=$1
mkdir -p runs/tte/log
pids=()
queues=("q4 g12 l8 q8 g4 l3" "q8 g12 l8 g4 q4 l3" "l3 l8 g12 g4 q8 q4" "g4 g12 l8 q8 l3 q4")
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        for model in ${queues[$gpu]}; do
            echo "$(date -u) $env_name $model $*"
            .venv/bin/python -m tgte.tte_run "$env_name" "$model" "$@"
        done
    ) >>"runs/tte/log/$env_name-$stage-$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
