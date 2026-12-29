#!/usr/bin/env bash
# Independent native rechecks after collecting both selectors.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
export CUDA_VISIBLE_DEVICES=""
mkdir -p runs/logs
.venv/bin/python -m scripts.check_science_resets
.venv/bin/python -m scripts.check_science_resets --extended
scripts/env_python.sh alfworld -m scripts.verify_alf_cache
for environment in alfworld sciworld webshop; do
    case "$environment" in
        alfworld) workers=8 ;;
        sciworld) workers=4 ;;
        webshop) workers=2 ;;
    esac
    for part in train starts; do
        scripts/env_python.sh "$environment" -m scripts.replay_check "$environment" --part "$part" --workers "$workers"
    done
    scripts/env_python.sh "$environment" -m scripts.check_solutions "$environment" --workers "$workers"
done
.venv/bin/python -m scripts.audit --stages prepare
.venv/bin/python -m scripts.analyze --prepare-only
.venv/bin/python -m scripts.evidence
