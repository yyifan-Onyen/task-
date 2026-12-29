#!/usr/bin/env bash
# Four independent smoke jobs. Use only train/dev tasks, never write to the study.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/runtime.sh
mkdir -p runs/checks
exec 9>>runs/.matrix.lock
flock -n 9 || { echo "The experiment controller is already running." >&2; exit 1; }
policy=${POLICY_PYTHON:-.venv/bin/python}
selector=${SELECTOR_PYTHON:-.venv-selector/bin/python}
if [[ ! -x "$selector" && -z "${SELECTOR_PYTHON:-}" ]]; then selector=$policy; fi
[[ -x "$policy" && -x "$selector" ]] || { echo "Missing Python environment." >&2; exit 1; }
root=$(mktemp -d "runs/checks/install-XXXXXXXX")
echo "Logs and isolated outputs in $root"

train_and_reload() {
    export CUDA_VISIBLE_DEVICES="$1"
    local env=$2 size=$3 budget=$4 pages=$5
    "$policy" -m tgte.train "$env" "$size" baseline --budget "$budget" --batch 24 \
        --pages "$pages" --out "$root/$env" --micro-tokens 8192
    "$policy" -m scripts.sample "$env" "$size" dev --batch 8 --take 2 \
        --adapter "$root/$env/adapter" --out "$root/$env/dev"
}

exercise_selector() {
    export CUDA_VISIBLE_DEVICES=3
    "$policy" -m scripts.sample webshop 4b train --take 4 --batch 16 --out "$root/selector/train"
    "$selector" -m scripts.nominate "$root/selector" --batch 4
}

children=()
train_and_reload 0 alfworld 8b 12288 300 >"$root/alfworld.log" 2>&1 & children+=("$!")
train_and_reload 1 sciworld 8b 12288 336 >"$root/sciworld.log" 2>&1 & children+=("$!")
train_and_reload 2 webshop 4b 5120 296 >"$root/webshop.log" 2>&1 & children+=("$!")
exercise_selector >"$root/selector.log" 2>&1 & children+=("$!")
failed=0
for pid in "${children[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then echo "Inspect $root/*.log" >&2; exit 1; fi

CUDA_VISIBLE_DEVICES="" "$policy" - "$root" "$selector" <<'PY'
import sys
from pathlib import Path
from scripts.environment import versions, policy_packages, selector_packages
from tgte.audit import audit_nominations
from tgte.identity import saved_adapter
from tgte.io import load, save
from tgte.selection import groups_from

root = Path(sys.argv[1])
result = dict(
    policy=versions([sys.executable], policy_packages),
    selector=versions([sys.argv[2]], selector_packages),
    training=[],
)
for env, budget in (("alfworld", 12288), ("sciworld", 12288), ("webshop", 5120)):
    folder = root / env
    report = load(folder / "complete.json")
    dev = load(folder / "dev/summary.json")
    assert report["updates"] > 0 and report["initial_adapter"] != report["final_adapter"]
    assert report["generated"] == report["budget"] == budget
    assert report["final_adapter"] == saved_adapter(folder / "adapter") == dev["identity"]["adapter"]
    assert dev["split"] == "dev" and dev["episodes"] == 8
    keys = ("model", "env", "seed", "trl", "gpu", "generated", "groups", "updates", "active_groups",
            "initial_adapter", "final_adapter", "trained_parameters")
    result["training"].append(dict(dev_episodes=dev["episodes"], **{k:report[k] for k in keys}))
    print(env, report["updates"], "TRL updates, adapter reloaded on dev")
folder = root / "selector"
grouped = groups_from(folder / "train")
_, stats = audit_nominations(folder, grouped)
assert len(grouped) == 4 and stats["calls"] > 0
result["nominations"] = dict(tasks=len(grouped), **stats)
print(stats["calls"], "legal nominations with verified prompt digests")
save(root / "installation_check.json", result)
PY
