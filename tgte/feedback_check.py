"""Does one edit's score say anything about another edit of the same task? Uses the LGTE pilot."""

import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
SEED = 20261230


def fields(edit):
    return {e["field"] for e in edit}


def exact(edit):
    return {json.dumps(e, sort_keys=True) for e in edit}


GROUPS = {
    "all": lambda a, b: True,
    "same_type": lambda a, b: bool(fields(a) & fields(b)),
    "other_type": lambda a, b: not fields(a) & fields(b),
    "shared_requirement": lambda a, b: bool(exact(a) & exact(b)),
}


def load():
    edits = defaultdict(list)
    for v in json.loads((ROOT / "results/lgte/pilot.json").read_text())["variants"]:
        if v["edit"]:
            edits[v["task"]["id"]].append(v["edit"])
    rows = defaultdict(dict)
    with open(ROOT / "results/lgte/labels.csv") as f:
        for r in csv.DictReader(f):
            rows[r["task"]][int(r["variant"])] = r
    # Labels number the edits 1-4 in the order of the frozen list.
    return {t: [(edits[t][i - 1], r[i]) for i in range(1, 5)] for t, r in rows.items()}


def compare(tasks, column, keep):
    pairs = {}
    for t, items in tasks.items():
        scores = [int(r[column]) / 8 for _, r in items]
        found = [
            (scores[i], scores[j])
            for i, j in itertools.permutations(range(4), 2)
            if keep(items[i][0], items[j][0])
        ]
        if found:
            pairs[t] = np.array(found)
    x = np.concatenate(list(pairs.values()))
    rng, names, draws = np.random.default_rng(SEED), list(pairs), []
    for _ in range(2000):
        b = np.concatenate([pairs[names[i]] for i in rng.integers(0, len(names), len(names))])
        if b.std(0).min() > 0:
            draws.append(np.corrcoef(b.T)[0, 1])
    middle, failed = (x[:, 1] >= 0.25) & (x[:, 1] <= 0.75), x[:, 0] == 0
    return {
        "pairs": len(x) // 2,
        "tasks": len(pairs),
        "correlation": float(np.corrcoef(x.T)[0, 1]),
        "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
        "middle_after_all_fail": float(middle[failed].mean()),
        "middle_after_some_success": float(middle[~failed].mean()),
    }


def main():
    tasks = load()
    out = {
        policy: {name: compare(tasks, column, keep) for name, keep in GROUPS.items()}
        for policy, column in (("4b-lora", "wins_4b"), ("8b-lora", "wins_8b"))
    }
    path = ROOT / "results/feedback/check.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
