"""Prepare the 32-pair task browser. Selections come only from the sealed files."""

import json
from pathlib import Path

from scripts.tte_dashboard import NAMES
from scripts.tte_verify import TRIAL, allocate_trials, tied_order
from tgte.core import instruction, read, sentence
from tgte.tte_panel import ALIASES, SPLITS, Panel, floor
from tgte.tte_pool import R
from tgte.tte_results import open_frozen

K = "32"
N_MODELS = 6


def indices(values):
    """One base-20 digit per stored menu index. The displayed IDs remain decimal."""
    digits = "0123456789ABCDEFGHIJ"
    assert all(0 <= j < len(digits) for j in values)
    return "".join(digits[j] for j in values)


def trial_ids(record, env, parent, pos, width, n, first):
    """Report exactly which initial outcomes each trial control consumed, in ranking order."""
    setting = record["budgets"][K]
    tags = []
    order = tied_order(env, parent, width)
    for name, key in TRIAL.items():
        score = record["predicted"][key][pos]
        ranked = sorted(order, key=lambda j: abs(score[j] - 0.5))
        units = setting["cost"][name]["candidates"] // 8
        used = ranked[: allocate_trials(n, units)[pos]]
        choice = min(used, key=lambda j: abs(first[j] - 4)) if used else ranked[0]
        assert setting["decisions"][name][pos] == choice
        tags.append(indices(used))
    return tags


def decision(record, env, parent, pos, width, n, first):
    setting = record["budgets"][K]
    picked = [setting["decisions"][m][pos] for m in NAMES]
    pred = [int(round(v * 10000)) for v in setting["predicted"]["tte"][pos]]
    return [indices(picked), pred, trial_ids(record, env, parent, pos, width, n, first)]


def environment(env):
    panel = Panel.open(env)
    records = open_frozen(panel)
    n = len(panel.groups[0])
    base, first, rebase, final = [
        panel.trials(stage).sum(axis=-1) for stage in ("base", "table", "rebase", "retest")
    ]
    text_index = {}
    tasks = []
    default = []
    reviews = {}
    if env == "web":
        reviews = {v["parent"]: v for v in read(R / "web-review.json")["sample"]}
    for index, key in enumerate(panel.ids):
        f, pos = divmod(index, n)
        m = panel.menus[key]
        original = instruction(m["task"]) if env == "web" else m["task"]["original"]
        labels = []
        for c in m["choices"]:
            if env == "web":
                parts = [sentence(e) for e in c["edit"]]
                assert " ".join(parts) == sentence(c["edit"])
            else:
                parts = [c["instruction"]]
            labels.append([text_index.setdefault(label, len(text_index)) for label in parts])
        shots, data = [], []
        for ai, alias in enumerate(ALIASES):
            trials = first[ai, index]
            shots.append(
                [
                    "".join(map(str, [base[ai, index, 0], *trials])),
                    "".join(map(str, [rebase[ai, index, 0], *final[ai, index]])),
                ]
            )
            data.append(
                [decision(records[s][alias][f], env, key, pos, panel.width, n, trials) for s in SPLITS]
            )
        title = key if env == "web" else floor(key)
        if key == "5832" or "Apple-None-Fridge-14/" in key:
            default.append(index)
        tasks.append(
            dict(
                id=key,
                title=title,
                original=original,
                labels=labels,
                shots=shots,
                data=data,
                review=reviews.get(key),
            )
        )
    assert len(default) == 1
    assert len(ALIASES) == N_MODELS
    # The published costs are for one complete deployment fold. They are invariant across targets.
    costs = []
    for split in SPLITS:
        rows = [r["budgets"][K]["cost"] for a in ALIASES for r in records[split][a]]
        assert all(row == rows[0] for row in rows)
        costs.append(
            [
                [rows[0][m][k] for k in ("target", "source_train", "source_test", "evaluation")]
                for m in NAMES
            ]
        )
    return dict(tasks=tasks, edits=list(text_index), default=default[0], n=n, costs=costs)


def build():
    data = {
        "web": environment("web"),
        "alf": environment("alf"),
        "aliases": ALIASES,
        "splits": SPLITS,
        "methods": NAMES,
        "probes": list(TRIAL),
    }
    template = Path(__file__).with_suffix(".html").read_text()
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    marker = "/* TASK_DATA */"
    assert template.count(marker) == 1
    out = R / "cases.html"
    out.write_text(template.replace(marker, encoded))
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
