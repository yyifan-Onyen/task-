#!/usr/bin/env bash
# Additional measurements on the frozen order of the 60 groups.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
py=.venv/bin/python
run=runs/linktask
mode=${1:-all}
case "$mode" in
    all|length|budget|frozen) ;;
    *) echo "Use all, length, budget or frozen" >&2; exit 1 ;;
esac
function measure_linktask_variants() {
    echo "$(date -u) starting $1"
    bash scripts/link-models.sh "$1"
    "$py" -m tgte.link_ablation report --experiment "$1" --audit 12
}
if [[ "$mode" == frozen ]]; then
    for name in budget k3 k4; do
        test -s "results/linktask/$name/frozen.json"
        measure_linktask_variants "$name"
    done
    echo "$(date -u) finished"
    exit 0
fi
if [[ "$mode" != length ]]; then
    "$py" -m tgte.link_ablation budget
    measure_linktask_variants budget
fi
if [[ "$mode" != budget ]]; then
    "$py" -m tgte.link_extend
    mkdir -p "$run/extension-screen"
    pids=()
    for gpu in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$gpu "$py" -m tgte.solve probe 8b "$run/extension.json" \
          "$run/extension-screen" --shard "$gpu" --shards 4 --batch 40 \
          > "$run/extension-screen/gpu$gpu.log" 2>&1 &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if (( rc )); then exit "$rc"; fi
    "$py" -m tgte.link_ablation lengths
    measure_linktask_variants k3
    measure_linktask_variants k4
fi
