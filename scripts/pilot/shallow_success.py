"""How shallow are successful and failed WebShop trajectories?

Run: .venv/bin/python scripts/pilot/shallow_success.py
"""

import collections
import glob
import gzip
import json
import random
import re

import numpy as np

D = {}
for m in ("4b", "8b"):
    g = collections.defaultdict(list)
    for f in sorted(glob.glob(f"runs/{m}/webshop/train/*.json.gz")):
        for e in json.load(gzip.open(f)):
            g[e["task"]["id"]].append(e)
    D[m] = g
asin = re.compile(r"^click\[(b[0-9a-z]{9})\]$")
DET = {"description", "features", "reviews", "attributes"}


def feats(e):
    acts = [s["action"].lower().strip() for s in e["steps"]]
    items = [a for a in acts if asin.match(a)]
    obs = [e["initial"]["obs"]] + [s["state"]["obs"] for s in e["steps"]]
    first = None
    for i, a in enumerate(acts):
        if asin.match(a):
            shown = [x.lower() for x in re.findall(r"\[button\] (B[0-9A-Z]{9}) \[button_\]", obs[i])]
            x = asin.match(a).group(1)
            first = shown.index(x) if x in shown else None
            break
    det = sum(1 for a in acts if a.startswith("click[") and a[6:-1] in DET)
    return dict(
        n=len(acts),
        items=len(set(items)),
        det=det,
        search=sum(a.startswith("search[") for a in acts),
        rank=first,
    )


for m, g in D.items():
    n = [len(v) for v in g.values()]
    k = np.array([sum(e["steps"][-1]["state"]["success"] for e in v) for v in g.values()])
    print(
        "\n==",
        m,
        "tasks",
        len(g),
        "attempts/task",
        set(n),
        "success",
        k.sum() / sum(n),
        "dist of wins 0..4",
        np.bincount(k, minlength=5),
    )
    for lab, flag in (("success", True), ("fail", False)):
        F = [feats(e) for v in g.values() for e in v if bool(e["steps"][-1]["state"]["success"]) == flag]
        N = len(F)
        print(
            lab,
            N,
            "one product opened %.1f%%" % (100 * np.mean([f["items"] == 1 for f in F])),
            "no detail tab %.1f%%" % (100 * np.mean([f["det"] == 0 for f in F])),
            "single search %.1f%%" % (100 * np.mean([f["search"] == 1 for f in F])),
            "first click = rank1 %.1f%%" % (100 * np.mean([f["rank"] == 0 for f in F])),
            "all four shallow %.1f%%"
            % (100 * np.mean([f["items"] == 1 and f["det"] == 0 and f["search"] == 1 for f in F])),
            "median steps",
            np.median([f["n"] for f in F]),
        )
# null-edit test: nothing about the task changes, only fresh attempts
rng = random.Random(0)
print("\nNULL EDIT (task unchanged)")
for m, g in D.items():
    W = {t: [int(bool(e["steps"][-1]["state"]["success"])) for e in v] for t, v in g.items()}
    R = []
    for _ in range(2000):
        P = S = 0
        A = []
        F = []
        for t, w in W.items():
            w = w[:]
            rng.shuffle(w)
            p, c = w[:2], w[2:]  # "parent" runs vs "candidate" runs of the SAME task
            if sum(p) == 0:
                continue
            P += 1
            if sum(c) < sum(p):
                S += 1
                A.append((np.mean(p) - np.mean(c)))
                F.append(t)
        R.append((P, S / P, np.mean(A)))
    R = np.array(R)
    print(
        m,
        "parents with >=1 win of 2: %.0f" % R[:, 0].mean(),
        'judged "harder" %.1f%%' % (100 * R[:, 1].mean()),
        "apparent drop %.1f pp" % (100 * R[:, 2].mean()),
    )
