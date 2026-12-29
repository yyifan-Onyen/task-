#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-report/bin/python -m scripts.verify_tables
.venv-report/bin/python -m reporting.markdown
.venv-report/bin/python -m reporting.paper
.venv-report/bin/python -m reporting.slides
bash scripts/render_slides.sh docs/report/TGTE-slides.pptx docs/report
.venv-report/bin/python -m reporting.review
