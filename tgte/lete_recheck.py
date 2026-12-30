"""Reload trained editors in reverse order and compare all greedy proposals to their saved IDs."""

import argparse
import os

from tgte.core import read, write
from tgte.lete_editor import apply_adapter, choose, load_base, prepare
from tgte.lete_eval import active, history, root
from tgte.lete_grpo import runs
from tgte.lete_pool import R, W


def check(s, k, n, original):
    base, tok = load_base(s)
    configs = [c for c in runs() if c["size"] == s and c["env"] != "solver"][::-1]
    for c in configs if original else configs[k::n]:
        env, run = c["env"], c["run"]
        turns = [t for t in range(1, c["tries"] + 1) if not original or run in active(env, s, t)[k::n]]
        if not turns:
            continue
        model = apply_adapter(base, c)
        menus = prepare(env, history(env, s, 0)[run], tok, c["tau"])
        out = []
        for t in turns:
            h = history(env, s, t - 1)[run]
            js, cost = choose(model, tok, menus, h, c["feedback"])
            previous = read(root(env, s) / f"proposals-{t}" / (run + ".json"))["actions"]
            changes = [i for i in h if previous[i] != js[i]]
            out.append(dict(t=t, count=len(h), differences=changes, seconds=cost["seconds"]))
        base = model.unload()
        print(env, s, run, [len(a["differences"]) for a in out], flush=True)
        if original:
            for a in out:
                write(
                    W / "same" / env / s / (run + str(a["t"]) + ".json"),
                    dict(**a, gpu=os.getenv("CUDA_VISIBLE_DEVICES")),
                )
        else:
            write(W / "recheck" / env / s / (run + ".json"), out)


def collect(original):
    results = {}
    for c in runs():
        if c["env"] != "solver":
            key = "/".join(c[k] for k in ("env", "size", "run"))
            results[key] = (
                [read(W / "same" / (key + str(t) + ".json")) for t in range(1, c["tries"] + 1)]
                if original
                else read(W / "recheck" / (key + ".json"))
            )
    n = sum(x["count"] for rows in results.values() for x in rows)
    d = sum(len(x["differences"]) for rows in results.values() for x in rows)
    print(n, d)
    write(
        R / ("recheck-original.json" if original else "recheck.json"),
        dict(proposals=n, differences=d, results=results),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", nargs="?")
    p.add_argument("shard", nargs="?", type=int, default=0)
    p.add_argument("shards", nargs="?", type=int, default=1)
    p.add_argument("--original", action="store_true")
    a = p.parse_args()
    if a.size:
        check(a.size, a.shard, a.shards, a.original)
    else:
        collect(a.original)
