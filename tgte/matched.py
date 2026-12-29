"""Exploratory paired retest. Freeze catalog matches before reading any retest scores."""

import argparse
from pathlib import Path

from tgte.core import load_spec, read, write
from tgte.report import POLICIES
from tgte.study import groups, key, save_spec, summary


def freeze(pilot, out):
    tasks = {t["id"]: t for t in load_spec(pilot / "frozen.json")["tasks"]}
    matches = [p for p in read(pilot / "pairs.json")["pairs"] if p["same_catalog_set"] and p["overlap"] > 0]
    if not matches:
        raise ValueError("No matching pairs")
    versions = [dict(task=tasks[p["id"]], edit=p[side]) for p in matches for side in ("left", "right")]
    save_spec(out / "frozen.json", versions, pairs=matches)


def analyze(folder, out):
    pool = load_spec(folder / "frozen.json")
    result = []
    data = {model: groups(folder / "eval" / model, pool["variants"], "eval", model) for model in POLICIES}
    for v in pool["variants"]:
        result.append(
            dict(
                id=v["task"]["id"],
                edit=v["edit"],
                models={m: summary(rows[key(v)]) for m, rows in data.items()},
            )
        )
    write(out / "summary.json", result)
    write(out / "frozen.json", read(folder / "frozen.json"))
    for v in result:
        print(v["edit"], {m: score["wins"] for m, score in v["models"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "analyze"))
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    (freeze if a.action == "freeze" else analyze)(a.source, a.out)
