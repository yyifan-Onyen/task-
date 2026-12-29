#!/usr/bin/env bash
set -eu
source scripts/runtime.sh
for i in 0 1 2 3; do
  size=4b; if [[ $i -ge 2 ]]; then size=8b; fi
  extra=''; if ((i%2)); then extra=--lora; fi
  CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m scripts.check_policy "$size" $extra > "runs/logs/check_$i.log" 2>&1 &
  jobs_array+=("$!")
done
for pid in "${jobs_array[@]}"; do wait "$pid"; done
