#!/usr/bin/env bash
# May be launched while the original four workers are still writing their independent blocks.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
blocks=$(.venv/bin/python -c 'from tgte.lete_solve import table_blocks; print(2*sum(1 for _ in table_blocks("table")))')
while (( $(find runs/lete/table -name '*.json' | wc -l) < blocks )); do sleep 10; done
.venv/bin/python -m tgte.lete_table --initial
if .venv/bin/python -c 'from tgte.lete_pool import R,read;raise SystemExit(not read(R/"augment.json")["ids"])'; then
   .venv/bin/python -m tgte.lete_pool --extra --workers 10
   bash scripts/lete-four.sh extra
fi
.venv/bin/python -m tgte.lete_table
