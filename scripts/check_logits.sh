#!/usr/bin/env bash
# Run only when the four GPUs are available after training the first matched seed.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
mkdir -p runs/logs
children=()
for i in 0 1 2 3; do
    size=4b
    arm=base
    if ((i>=2)); then size=8b; fi
    if ((i%2)); then arm=self; fi
    CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m scripts.check_logits --size "$size" --arm "$arm" \
      >"runs/logs/logit_check_$i.log" 2>&1 &
    children+=("$!")
done
failed=0
for pid in "${children[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then echo 'Inspect runs/logs/logit_check_*.log' >&2; exit 1; fi
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.check_logits --summarize
