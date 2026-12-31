"""Export goals and locked assignments without scores, forecasts or witness paths."""

import csv
import io
import json
from pathlib import Path

from tgte.core import digest, instruction, read
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS, Panel
from tgte.tte_pool import R, load_gzip
from tgte.tte_select import METHODS

FEATURED = ("structural", "tte", "probe_shared")
TASK_FIELDS = {
    "web": ("id", "category", "below", "terms", "title", "navigation", "original"),
    "alf": ("id", "split", "seed", "ops", "original"),
}
COLUMNS = ("holdout", "model", "fold", "k", "method", "parent", "j")


def goal(env, menu, j):
    """Use only the reset arguments and the text the agent saw."""
    task = {key: menu["task"][key] for key in TASK_FIELDS[env]}
    c = menu["choices"][j]
    edit = c["edit"]
    prompt = instruction(task, edit) if env == "web" else c["instruction"]
    return dict(env=env, parent=task["id"], j=j, task=task, edit=edit, instruction=prompt)


def assignments(panel, records):
    for split in SPLITS:
        for k in BUDGETS:
            for method in METHODS:
                for alias in ALIASES:
                    folds = records[split][alias]
                    for f, (parents, fold) in enumerate(zip(panel.groups, folds, strict=True)):
                        assert fold["target"] == alias and fold["fold"] == f
                        assert [panel.ids[i] for i in fold["test"]] == parents
                        indices = fold["budgets"][str(k)]["decisions"][method]
                        for item, j in zip(parents, indices, strict=True):
                            if type(j) is not int or not 0 <= j < panel.width:
                                raise ValueError(f"Bad edit index for {item}")
                            yield split, alias, f, k, method, item, j


def line(record):
    return json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def task_files():
    """Only read the menus, split, lock and original predictions for each environment."""
    yield Path("tasks/README.md"), (R / "TASKS.md").read_bytes()
    for env in ("web", "alf"):
        panel = Panel.open(env)
        lock = read(R / f"{env}-lock.json")
        records = load_gzip(R / f"{env}-predictions.json.gz")
        assert lock["menus"] == digest(panel.menus)
        assert lock["split"] == digest(read(R / f"{env}-split.json"))
        assert lock["predictions"] == digest(records)
        assert tuple(lock["methods"]) == METHODS and tuple(lock["budgets"]) == BUDGETS
        directory = Path("tasks") / env
        goals = {(i, j): goal(env, panel.menus[i], j) for i in panel.ids for j in range(panel.width)}
        yield directory / "menu.jsonl", "".join(map(line, goals.values())).encode()
        selected = {name: [] for name in FEATURED}
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for row in assignments(panel, records):
            writer.writerow(row)
            _, _, _, k, method, parent, j = row
            if k == 32 and method in selected:
                entry = dict(zip(COLUMNS, row, strict=True))
                entry.update(goals[parent, j])
                selected[method].append(line(entry))
        yield directory / "assignments.csv", stream.getvalue().encode()
        for method, entries in selected.items():
            assert len(entries) == len(panel.ids) * len(SPLITS) * len(ALIASES)
            yield directory / f"{method}-32.jsonl", "".join(entries).encode()
