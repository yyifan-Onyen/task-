#!/usr/bin/env bash
# Run from verified menus (default) or regenerate them separately with "menus".
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
export PYTHONOPTIMIZE=0  # Validation uses assertions.
py=${TTE_PYTHON:-.venv/bin/python}
mode=${1:-report}
envs=(web alf)
if [[ -n ${2:-} ]]; then envs=("$2"); fi

freeze_predictions() {
    "$py" -m tgte.tte_select "$1"
    "$py" -m tgte.tte_robust "$1" --seal
    "$py" -m tgte.tte_restricted "$1"
    "$py" -m tgte.tte_stats "$1" --initial
}

audit_first_measurements() {
    "$py" -m tgte.tte_audit "$1" base
    "$py" -m tgte.tte_audit "$1" table
    freeze_predictions "$1"
    if [[ "$1" == alf ]]; then
        "$py" -m tgte.tte_actions base --collect
        "$py" -m tgte.tte_actions table --collect
    fi
}

report_measurements() {
    "$py" -m tgte.tte_inventory "$1"
    "$py" -m tgte.tte_stats "$1"
    "$py" -m tgte.tte_results "$1"
    "$py" -m tgte.tte_effects "$1"
    "$py" -m tgte.tte_reference "$1"
    "$py" -m tgte.tte_coverage "$1"
    "$py" -m tgte.tte_costs "$1"
    "$py" -m tgte.tte_decisions "$1"
    "$py" -m scripts.tte_curves "$1"
    "$py" -m tgte.tte_robust "$1"
    if [[ "$1" == alf ]]; then
        for stage in base table rebase retest; do
            "$py" -m tgte.tte_actions "$stage"
        done
    fi
}

audit_retests() {
    "$py" -m tgte.tte_audit "$1" rebase
    "$py" -m tgte.tte_audit "$1" retest
    if [[ "$1" == alf ]]; then
        "$py" -m tgte.tte_actions rebase --collect
        "$py" -m tgte.tte_actions retest --collect
    fi
    report_measurements "$1"
}

replay_measurements() {
    for stage in base table rebase retest; do
        "$py" -m tgte.tte_audit "$1" "$stage" --replay 1 --workers "${TTE_WORKERS:-8}"
    done
}

for env in "${envs[@]}"; do
    [[ "$env" == web || "$env" == alf ]] || exit 2
    case "$mode" in
        menus)
            if [[ "$env" == web ]]; then
                "$py" -m tgte.tte_pool
            else
                scripts/env_python.sh alfworld -m tgte.tte_house
            fi
            "$py" -m tgte.tte_panel "$env"
            "$py" -m tgte.tte_inventory "$env" --collect
            "$py" -m tgte.tte_verify "$env" --workers "${TTE_WORKERS:-8}"
            ;;
        all)
            bash scripts/tte-four.sh "$env" base
            "$py" -m tgte.tte_audit "$env" base
            "$py" -m tgte.tte_stats "$env" --base
            bash scripts/tte-four.sh "$env" table
            audit_first_measurements "$env"
            bash scripts/tte-four.sh "$env" rebase retest
            audit_retests "$env"
            replay_measurements "$env"
            ;;
        freeze) audit_first_measurements "$env" ;;
        final) audit_retests "$env" ;;
        refit) freeze_predictions "$env" ;;
        report) report_measurements "$env" ;;
        replay) replay_measurements "$env" ;;
        *) echo "Use menus, all, freeze, final, refit, report or replay" >&2; exit 2 ;;
    esac
done
