#!/usr/bin/env bash
# One policy per card, with exactly the same frozen inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
out=${1:-runs/tgte/expanded}
.venv/bin/python -m tgte.freeze "$out"
bash scripts/four.sh eval "$out/frozen.json" "$out/eval"
