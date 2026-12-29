#!/usr/bin/env bash
# Resume an inactive, partially completed evaluation. Only allocate idle GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
policy=${1:?policy}
shift
if (( !$# )); then echo 'Specify at least one device' >&2; exit 1; fi
out=runs/tgte/expanded
devices=("$@")
pids=()
for i in "${!devices[@]}"; do
    gpu=${devices[$i]}
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m tgte.solve eval "$policy" \
        "$out/frozen.json" "$out/eval/$policy" --batch-shard "$i" --batch-shards "${#devices[@]}" \
        > "$out/eval/resume-$policy-gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
