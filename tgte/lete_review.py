"""Generate an outcome-blind checklist and a sensitivity analysis on flagged parents."""

import argparse
import csv
from pathlib import Path

from tgte.core import digest, instruction, product, read, write
from tgte.lete_editor import data
from tgte.lete_eval import root
from tgte.lete_pool import SEED, SIZES, R
from tgte.lete_results import estimate, groups
from tgte.linked import upper_price


def sample_keys(env):
    _, split = data(env)
    selected = read(R / "evaluation" / env / "locked.json")
    for s in SIZES:
        for i in sorted(split["test"], key=lambda i: digest([SEED, "review", s, i]))[
            : (8 if env == "web" else 4)
        ]:
            yield i, selected[s]["lete0"][i]


def sample(env):
    menus, _ = data(env)
    docs = []
    for i, j in sample_keys(env):
        m = menus[i]
        c = m["choices"][j]
        if env == "web":
            p = product(c["witness"])
            text = instruction(m["task"], c["edit"])
            witness = c["witness"]
            detail = p["Title"] + " ($%.2f)" % (upper_price(p) / 100)
        else:
            text = c["instruction"]
            witness = " / ".join(c["actions"])
            detail = m["task"]["original"]
        docs.append(dict(id=i, choice=j, instruction=text, witness=witness, detail=detail))
    return sorted(docs, key=digest)


def checklist(env, dest):
    rows = sample(env)
    with Path(dest).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "原题编号",
                "改法序号",
                "实际题面",
                "回放商品或路径",
                "标题及价格上限或原始任务",
                "表述清晰",
                "品类和属性正确",
                "要求合理且不冲突",
                "评分符合意图",
                "备注",
            ]
        )
        for r in rows:
            writer.writerow([*r.values(), "", "", "", "", ""])


def sensitivity():
    qa = read(R / "web-review.json")
    assert set(sample_keys("web")) == {(r["i"], r["j"]) for r in qa}
    excluded = {r["i"] for r in qa if r["flag"]}
    ids = [i for i in data("web")[1]["test"] if i not in excluded]
    out = dict(excluded=sorted(excluded), n=len(ids))
    for s in SIZES:
        raw = groups("web", read(root("web", s) / "results.json"), ids)
        errors = {k: abs(y / 8 - 0.5) for k, y in raw.items()}
        out[s] = {k: estimate(errors["lete"] - errors[k]) for k in ("prompt", "blind", "random", "rule")}
    write(R / "web-sensitivity.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=("web", "alf", "sensitivity"))
    p.add_argument("dest", nargs="?")
    a = p.parse_args()
    if a.env == "sensitivity":
        sensitivity()
    else:
        checklist(a.env, a.dest)
