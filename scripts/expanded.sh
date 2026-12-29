#!/usr/bin/env bash
# Independent replication on the newer seed pool with a single fixed navigation prompt.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
py=.venv/bin/python
for pilot in navigation navigation-v2; do
    dest="runs/tgte/$pilot"
    bash scripts/four.sh probe "configs/$pilot.json" "$dest/probe"
    "$py" -m tgte.study "configs/$pilot.json" "$dest"
    "$py" -m tgte.audit "$dest" "results/$pilot" --workers 4
    cp "$dest/gate.json" "results/$pilot/"
done
dest=runs/tgte/expanded
results=results/expanded
"$py" -m tgte.curate
bash scripts/four.sh probe configs/expanded.json "$dest/probe"
"$py" -m tgte.study configs/expanded.json "$dest"
bash scripts/author.sh "$dest"
"$py" -m tgte.pairs "$dest" "$results" --menus verified
"$py" -m tgte.catalog_pairs "$dest"
"$py" -m tgte.pair_pool
"$py" -m tgte.review_pairs
bash scripts/evaluate-expanded.sh "$dest"
"$py" -m tgte.diagnostics "$dest" "$results"
"$py" -m tgte.report "$dest" "$results"
"$py" -m tgte.audit "$dest" "$results" --workers 10
"$py" -m tgte.brief "$results"
