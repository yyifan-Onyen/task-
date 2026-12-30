#!/usr/bin/env bash
# Full gated WebShop pipeline, using cached selector baselines from the expanded run.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
py=.venv/bin/python
run=runs/linktask
result=results/linktask
mkdir -p "$run/screen"
"$py" -m tgte.link_pool extra
pids=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu "$py" -m tgte.solve probe 8b "$run/extra.json" "$run/screen" \
      --shard "$gpu" --shards 4 --batch 40 >"$run/screen/gpu$gpu.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$py" -m tgte.link_pool select
"$py" -m tgte.link_build pilot
bash scripts/link-four.sh pilot 8b
"$py" -m tgte.link_stats pilot 8b --audit 6
name=pilot
while true; do
    decision=$("$py" -c 'from tgte.core import read; import sys; print(read(sys.argv[1])["decision"])' "$result/$name/summary.json")
    case "$decision" in
        main) break ;;
        loosen) name=relaxed; level=1/8 ;;
        limit) name=limit; level=1/1000000 ;;
        tighten) name=tight; level=1/2 ;;
        stop_floor|stop_close) echo "Pilot ended with $decision"; exit 0 ;;
        *) echo "Unknown pilot decision" >&2; exit 1 ;;
    esac
    "$py" -m tgte.link_build "$name" --level "$level"
    bash scripts/link-four.sh "$name" 8b --only link
    "$py" -m tgte.link_stats "$name" 8b --base pilot --audit 4
done
"$py" -m tgte.link_build main --main
"$py" -m tgte.link_review --selection
bash scripts/link-models.sh main
"$py" -m tgte.link_stats main 4b 8b-lora 32b granite --audit 12
"$py" -m tgte.link_review
"$py" -m tgte.link_report
"$py" -m tgte.link_brief
