#!/usr/bin/env bash
# Requires the local model snapshots, frozen baseline adapters and simulators.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
python_bin=.venv/bin/python
base=runs/tgte
bash scripts/four.sh probe configs/diagnostic.json "$base/diagnostic/probe"
"$python_bin" -m tgte.study configs/diagnostic.json "$base/diagnostic" --controls
bash scripts/four.sh eval "$base/diagnostic/frozen.json" "$base/diagnostic/eval"
bash scripts/pilot.sh "$base/pilot"
for part in diagnostic pilot; do
    "$python_bin" -m tgte.report "$base/$part" "results/$part"
    "$python_bin" -m tgte.audit "$base/$part" "results/$part"
done
"$python_bin" -m tgte.pairs "$base/pilot" results/pilot
if "$python_bin" -c 'from tgte.core import read
raise SystemExit(not any(p["same_catalog_set"] for p in read("results/pilot/pairs.json")["pairs"]))'; then
    "$python_bin" -m tgte.matched freeze results/pilot "$base/matched"
    bash scripts/four.sh eval "$base/matched/frozen.json" "$base/matched/eval"
    "$python_bin" -m tgte.matched analyze "$base/matched" results/matched
    "$python_bin" -m tgte.audit "$base/matched" results/matched --workers 4
fi
bash scripts/transfer.sh "$base/alfworld"
