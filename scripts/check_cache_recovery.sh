#!/usr/bin/env bash
# Only for the recorded WebShop checkpoint in the trajectory archive.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
mkdir -p runs/logs
children=()
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m scripts.check_cache_recovery \
        --results "runs/checks/hotfix/gpu$i" >"runs/logs/recovery_$i.log" 2>&1 &
    children+=("$!")
done
failed=0
for pid in "${children[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then echo 'Inspect runs/logs/recovery_*.log' >&2; exit 1; fi
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.check_cache_recovery --combine
