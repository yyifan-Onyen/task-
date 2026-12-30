"""Descriptive ALFWorld command diagnostics from the audited native observations."""

import argparse
import hashlib
from collections import Counter

import numpy as np

from tgte.core import read, write
from tgte.lete_house import unpack_edit
from tgte.tte_panel import ALIASES, Panel
from tgte.tte_pool import R, W, load_gzip
from tgte.tte_stats import bootstrap, interval, ratio

FIELDS = ("episodes", "actions", "nothing", "take", "missing_from", "picked", "target_picked", "wins")


def count(r):
    obj = unpack_edit(r["task"]["id"], [])[0].lower()
    values = Counter(episodes=1, wins=int(r["ok"]), actions=len(r["steps"]))
    for s, frame in zip(r["steps"], r["frames"][1:], strict=True):
        act = s["action"]
        obs = frame["obs"]
        values["nothing"] += int(obs == "Nothing happens.")
        if act.startswith("take "):
            values["take"] += 1
            values["missing_from"] += int(" from " not in act)
        if obs.startswith("You pick up the "):
            values["picked"] = 1
            if obs.lower().startswith(f"you pick up the {obj} "):
                values["target_picked"] = 1
    assert values["wins"] <= values["target_picked"] <= values["picked"]
    return values


def collect(panel, stage):
    data = read(R / f"alf-{stage}.json")
    result = {}
    for a in ALIASES:
        rows = {i: Counter() for i in panel.ids}
        inventory = data["policies"][a]
        for name, checksum in inventory["files"].items():
            file = W / "alf" / stage / a / name
            assert hashlib.sha256(file.read_bytes()).hexdigest() == checksum
            for r in load_gzip(file)["rows"]:
                rows[r["task"]["id"]].update(count(r))
        pairs = [[rows[i][f] for f in FIELDS] for i in panel.ids]
        totals = dict(zip(FIELDS, np.sum(pairs, 0).tolist(), strict=True))
        for key in ["episodes", "actions", "wins"]:
            assert totals[key] == inventory["cost"][key]
        result[a] = pairs
    return dict(order=panel.ids, fields=list(FIELDS), rows=result)


def report(panel, stage, raw):
    assert raw["order"] == panel.ids and raw["fields"] == list(FIELDS)
    w = bootstrap(len(panel.ids))
    observed = panel.trials(stage).sum((2, 3))
    results = {}
    for j, a in enumerate(ALIASES):
        rows = np.array(raw["rows"][a])
        assert np.array_equal(rows[:, -1], observed[j])
        measured = dict(zip(FIELDS, (w @ rows).T, strict=True))
        rates = {}
        for num, den in [
            ("nothing", "actions"),
            ("missing_from", "take"),
            ("picked", "episodes"),
            ("target_picked", "episodes"),
            ("wins", "target_picked"),
        ]:
            rates[f"{num}_per_{den}"] = interval(ratio(measured[num], measured[den]))
        results[a] = dict(counts=dict(zip(FIELDS, rows.sum(0).tolist(), strict=True)), rates=rates)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["base", "table", "rebase", "retest"])
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    panel = Panel.open("alf")
    src = R / f"alf-{args.stage}-commands.json"
    if args.collect:
        write(src, collect(panel, args.stage))
    out = report(panel, args.stage, read(src))
    write(R / f"alf-{args.stage}-actions.json", out)
    for a, v in out.items():
        print(a, v["counts"])
