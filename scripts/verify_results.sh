#!/usr/bin/env bash
# The project bundle has all required inputs. No original weights or simulators.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv-report/bin/python ]]; then
    default_python=.venv-report/bin/python
elif [[ -x .venv/bin/python ]]; then
    default_python=.venv/bin/python
else
    default_python=python3
fi
python_bin=${VERIFY_PYTHON:-$default_python}
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet --check configs/{protocol,analysis,extended,deferral,repeat,runtime}.sha256
"$python_bin" -m scripts.verify_tables
"$python_bin" -m scripts.reproduce
"$python_bin" -m scripts.handoffs --verify
"$python_bin" -m scripts.alf_outcomes --verify
if [[ -f results/cache_recovery.json ]]; then
    "$python_bin" -m scripts.check_cache_recovery --verify
fi
"$python_bin" -m scripts.diagnostics --verify
if [[ -f results/execution.json ]]; then
    "$python_bin" -m scripts.execution --verify
fi
if [[ -f results/deferral/summary.json ]]; then
    "$python_bin" -m scripts.compare_deferral --reproduce
fi
if [[ -f results/stability/summary.json ]]; then
    "$python_bin" -m scripts.compare_repeat --verify
fi
