#!/usr/bin/env bash
# Offline reconstruction from published panels, optionally starting with every logged action.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
export TTE_PYTHON=${TTE_PYTHON:-.venv-tte/bin/python}
export CUDA_VISIBLE_DEVICES=""
if (( $# > 1 )) || [[ -n ${1:-} && $1 != --trajectories ]]; then
    echo "Usage: bash scripts/tte-reproduce.sh [--trajectories]" >&2
    exit 2
fi

if [[ -f SHA256SUMS ]]; then sha256sum --quiet -c SHA256SUMS; fi
"$TTE_PYTHON" -IS scripts/tte_verify.py
if [[ ${1:-} == --trajectories ]]; then
    if [[ -f TRAJECTORIES.sha256 ]]; then sha256sum --quiet -c TRAJECTORIES.sha256; fi
    for env in web alf; do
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
"$TTE_PYTHON" -m scripts.tte_dashboard
"$TTE_PYTHON" -m scripts.tte_cases
"$TTE_PYTHON" paper/tte_tables.py --check
"$TTE_PYTHON" paper/tte_zh_tables.py
if [[ -f SHA256SUMS ]]; then sha256sum --quiet -c SHA256SUMS; fi
echo "TTE analysis and manuscript tables verified"
