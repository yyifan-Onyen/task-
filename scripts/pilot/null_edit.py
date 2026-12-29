"""How often does an unchanged task look 'harder' after filtering on a few runs?

Run: .venv/bin/python scripts/pilot/null_edit.py
"""

import collections
import glob
import gzip
import json
import random

import numpy as np

W = {}
for env in ("webshop", "alfworld", "sciworld"):
    for m in ("4b", "8b"):
        g = collections.defaultdict(list)
        for f in sorted(glob.glob(f"runs/{m}/{env}/train/*.json.gz")):
            for e in json.load(gzip.open(f)):
                g[e["task"]["id"]].append(int(bool(e["steps"][-1]["state"]["success"])))
        W[env, m] = dict(g)
rng = random.Random(1)
print(
    'Null edit: candidate IS the original task. Rule: parent wins>=1, candidate wins fewer but >=1 (still "solvable")'
)
for (env, m), g in W.items():
    o = W[env, "8b" if m == "4b" else "4b"]
    a = []
    for _ in range(2000):
        P = S = S1 = 0
        d = []
        for t, w in g.items():
            w = w[:]
            rng.shuffle(w)
            p, c = sum(w[:2]), sum(w[2:])
            if p == 0:
                continue
            P += 1
            S += c < p
            if 0 < c < p:
                S1 += 1
        a.append((P, S / max(P, 1), S1 / max(P, 1)))
    a = np.mean(a, 0)
    k = np.array([sum(w) for w in g.values()])
    print(
        env,
        m,
        "n",
        len(g),
        "wins0-4",
        np.bincount(k, minlength=5),
        "parents %.0f fewer %.1f%% fewer&solvable %.1f%%" % (a[0], 100 * a[1], 100 * a[2]),
    )
# select "hard" tasks with one model, measure on the other
print("\nTasks hard for A (0/4) : success rate for B, vs all tasks")
for env in ("webshop", "alfworld", "sciworld"):
    for A, B in (("4b", "8b"), ("8b", "4b")):
        h = [t for t, w in W[env, A].items() if sum(w) == 0]
        print(
            env,
            A,
            "->",
            B,
            "n",
            len(h),
            "B on A-hard %.1f%%" % (100 * np.mean([np.mean(W[env, B][t]) for t in h])),
            "B on all %.1f%%" % (100 * np.mean([np.mean(w) for w in W[env, B].values()])),
        )
