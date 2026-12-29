#!/usr/bin/env bash
# Complete foreground pipeline. Run in a prepared working copy from the project root.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
mkdir -p runs/logs
scripts/setup.sh check
.venv/bin/python -m scripts.matrix --gpus 0 1 2 3 | tee -a runs/logs/study.log
bash scripts/check_logits.sh
bash scripts/check_preparation.sh
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.audit
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.analyze --workers 4
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.ledgers
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.handoffs
if [[ "${CONTROL_SEEDS:-0}" != 0 ]]; then
    extra=(--n-seeds "$CONTROL_SEEDS")
    if [[ "${CONTROL_EXTENDED:-1}" == 1 ]]; then extra+=(--extended); fi
    .venv/bin/python -m scripts.deferral run --gpus 0 1 2 3 "${extra[@]}" | tee -a runs/logs/deferral.log
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.compare_deferral "${extra[@]}"
fi
if [[ -n "${REPEAT_SCOPE:-}" ]]; then
    .venv/bin/python -m scripts.repeat run --gpus 0 1 2 3 --scope "$REPEAT_SCOPE" | tee -a runs/logs/repeat.log
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.compare_repeat --scope "$REPEAT_SCOPE"
fi
bash scripts/check_evaluation.sh
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.alf_outcomes
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.diagnostics --replays
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m scripts.execution
bash scripts/verify_results.sh
