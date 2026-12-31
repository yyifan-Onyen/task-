#!/usr/bin/env bash
# Offline reconstruction from published panels, optionally starting with every logged action.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
export PYTHONOPTIMIZE=0  # Validation uses assertions.
export TTE_PYTHON=${TTE_PYTHON:-.venv-tte/bin/python}
export CUDA_VISIBLE_DEVICES=""
if (( $# > 2 )) || [[ $# -ge 1 && ${1:-} != --trajectories ]] ||
   [[ $# -eq 2 && $2 != web && $2 != alf ]]; then
    echo "Usage: bash scripts/tte-reproduce.sh [--trajectories [web|alf]]" >&2
    exit 2
fi

if [[ -f SHA256SUMS ]]; then sha256sum --quiet -c SHA256SUMS; fi
"$TTE_PYTHON" -IS scripts/tte_verify.py
if [[ ${1:-} == --trajectories ]]; then
    if [[ -f TRAJECTORIES.sha256 ]]; then sha256sum --quiet -c TRAJECTORIES.sha256; fi
    envs=(web alf)
    if [[ -n ${2:-} ]]; then envs=("$2"); fi
    for env in "${envs[@]}"; do
        if [[ -f TRAJECTORIES-$env.sha256 ]]; then sha256sum --quiet -c "TRAJECTORIES-$env.sha256"; fi
        for stage in base table rebase retest; do
            echo "Reconstructing $env $stage from its logs"
            "$TTE_PYTHON" -m tgte.tte_audit "$env" "$stage" --portable --workers "${TTE_WORKERS:-5}"
            if [[ $env == alf ]]; then
                "$TTE_PYTHON" -m tgte.tte_actions "$stage" --collect
            fi
        done
    done
fi

echo "Rebuilding the pilot, transfer models, calibration and frozen decisions"
"$TTE_PYTHON" -m tgte.tte_pilot
bash scripts/tte.sh refit
echo "Recomputing estimates, intervals, cost curves and task exports"
bash scripts/tte.sh report
"$TTE_PYTHON" -m tgte.tte_check
"$TTE_PYTHON" -I scripts/tte_verify_transfer.py
"$TTE_PYTHON" -m scripts.tte_dashboard
"$TTE_PYTHON" -m scripts.tte_cases
"$TTE_PYTHON" paper/tte_tables.py --check
"$TTE_PYTHON" paper/tte_zh_tables.py
if [[ -f SHA256SUMS ]]; then sha256sum --quiet -c SHA256SUMS; fi
echo "TTE analysis and manuscript tables verified"
