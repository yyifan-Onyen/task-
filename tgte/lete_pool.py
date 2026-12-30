"""Enumerate the complete verified WebShop menu, before looking at edited outcomes."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tgte.browser import Browser
from tgte.candidates import offers
from tgte.core import digest, load_spec, meets, product, read, write
from tgte.lgte_audit import near_miss
from tgte.lgte_pool import options_for, purchase, search, supports, verify
from tgte.linked import listed_order

R = Path("results/lete")
W = Path("runs/lete")
SEED = 20261230
SIZES = ("4b", "8b")


def frozen(path, obj):
    if path.exists() and read(path) != obj:
        raise ValueError(f"{path} differs from existing data")
    write(path, obj)


def split():
    src = Path("results/lgte")
    old = read(src / "selection.json")
    tasks = {v["task"]["id"]: v["task"] for v in load_spec(src / "screen.json")["variants"]}
    train, hold = [[i for i in old[k] if tasks[i].get("title")] for k in ("pilot", "reserve")]
    hold.sort(key=lambda i: digest([SEED, "lete", i]))
    assert len(train) == 102 and len(set(train + hold)) == 209
    groups = dict(train=train, dev=hold[:47], test=hold[47:])
    frozen(R / "split.json", groups)
    anchors = {i: {} for i in train + hold}
    for size in SIZES:
        for path in sorted(Path("runs/lgte/screen", size + "-lora").glob("*.json")):
            for row in read(path)["rows"]:
                i = row["task"]["id"]
                if i not in anchors or row["repeat"] != old["screen"][i]["repeats"][SIZES.index(size)]:
                    continue
                assert row["ok"] and row["task"] == tasks[i] and min(old["screen"][i]["wins"]) >= 5
                anchors[i][size] = purchase(row["frames"][-1])
    return [(tasks[i], [anchors[i][s] for s in SIZES]) for i in train + hold]


def build(browser, task, old, extra=False):
    ranks, routes = search(browser, task)
    menu = [e for e in offers(task, routes, order_fn=listed_order) if all(not meets(o, e) for o in old)]
    if extra:
        # Distinct price tiers actually exhibited in search. Do not duplicate existing thresholds.
        possible = {listed_order(product(a), {})["cents"] for a in ranks}
        caps = [
            dict(field="max_cents", value=v) for v in sorted(possible) if v < min(o["cents"] for o in old)
        ]
        previous = len(menu)
        menu.extend(e for e in caps if e not in menu)
    accepted = [{a for a in ranks if supports(a, [e])} for e in menu]
    trials = []
    for n in ((1,) if extra else (1, 2)):
        for ids in itertools.combinations(range(len(menu)), n):
            if extra and max(ids) < previous:
                continue
            edits = [menu[i] for i in ids]
            if any(sum(e["field"] == f for e in edits) > 1 for f in ("max_cents", "option")):
                continue
            common = set.intersection(*(accepted[j] for j in ids))
            if not common:
                continue
            replay = verify(browser, task, edits, old, sorted(common, key=ranks.get), routes, ranks)
            if not replay:
                continue
            o = listed_order(product(replay["witness"]), options_for(edits))
            tests = [near_miss(task, edits, o, j) for j in range(n)]
            if not all(tests):
                continue
            trials.append(dict(**replay, ids=list(ids)))
    return dict(task=task, menu=menu, choices=trials, old=[o["asin"] for o in old])


def worker(rows, extra):
    with Browser() as browser:
        for task, old in rows:
            i = task["id"]
            target = W / ("supplement" if extra else "menu") / (i + ".json")
            if target.exists():
                continue
            result = build(browser, task, old, extra)
            if not extra:
                assert len(result["choices"]) >= 3
            write(target, result)
            print(i, len(result["choices"]), flush=True)


def menu(i):
    base = read(W / "menu" / (i + ".json"))
    path = W / "supplement" / (i + ".json")
    if (R / "augment.json").exists() and i in read(R / "augment.json")["ids"]:
        more = read(path)
        assert base["menu"] == more["menu"][: len(base["menu"])]
        base.update(menu=more["menu"], choices=base["choices"] + more["choices"])
    return base


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    jobs = split()
    if a.extra:
        chosen = read(R / "augment.json")["ids"]
        jobs = [row for row in jobs if row[0]["id"] in chosen]
    with ProcessPoolExecutor(a.workers) as pool:
        futures = [pool.submit(worker, jobs[i :: a.workers], a.extra) for i in range(a.workers)]
        for f in futures:
            f.result()
    data = {i: menu(i) for i in [job[0]["id"] for job in jobs]}
    print("verified", len(data), sum(len(m["choices"]) for m in data.values()))
    write(
        R / ("supplement-index.json" if a.extra else "menu-index.json"),
        {i: dict(count=len(m["choices"]), sha256=digest(m)) for i, m in data.items()},
    )
