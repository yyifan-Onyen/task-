"""Generate verified WebShop candidates and run A. No evaluation results are inputs."""

import argparse
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tgte.browser import Browser
from tgte.candidates import offers, search, verify
from tgte.core import digest, read, seeds, write
from tgte.evolve import choose, run_batch, to_screen
from tgte.solve import Model, model_info
from tgte.study import groups, key, original

EXTRA = ("success-only", "no-cost", "cost-only")
CONFIG = Path("configs/expanded.json")
FOLDER = Path("runs/tgte/expanded")


def ablate(task, options, selected):
    """The same validated menu, with only one change to the position ranking."""
    valid = [i for i, o in enumerate(options) if o["valid"]]
    result = dict(selected)
    if not valid:
        return dict(result, **{a: [] for a in EXTRA})

    def position(i):
        edit = options[i]["edit"]
        return edit.get("key", edit["field"])

    fields = sorted({position(i) for i in valid})
    rng = random.Random(int(digest(["random", task["id"]])[:8], 16))
    field = rng.choice(fields)
    # Choose the position uniformly, so a field with many menu values gets no extra weight.
    result["random"] = [rng.choice([i for i in valid if position(i) == field])]

    def decision(i):
        o = options[i]
        return (o["errors"] > 0, -o["u"], -o["cost"])

    result["decision-evidence"] = [min(valid, key=decision)]
    result["success-only"] = [min(valid, key=lambda i: decision(i)[1:])]
    # The value order is already randomized by a fixed digest of task ID and edit.
    result["no-cost"] = [min(valid, key=lambda i: decision(i)[:2])]
    result["cost-only"] = [min(valid, key=lambda i: -options[i]["cost"])]
    return result


def build_shard(jobs):
    with Browser() as browser:
        for folder, task, rows in jobs:
            target = folder / "verified" / (task["id"] + ".json")
            source = digest(rows)
            if target.exists():
                assert read(target)["source"] == source
                continue
            routes = search(browser, task)
            menu = [verify(browser, task, rows, routes, e) for e in offers(task, routes)]
            write(target, dict(task=task, source=source, search_ids=list(routes), options=menu))
            print(task["id"], sum(c["valid"] for c in menu), "/", len(menu), flush=True)


def build(folder, tasks, workers):
    data = groups(folder / "probe/32b", original(tasks), "probe", "32b")
    todo = [(folder, v["task"], data[key(v)]) for v in original(tasks)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(build_shard, [todo[i::workers] for i in range(workers)]))


def author(folder, tasks, shard):
    data = groups(folder / "probe/32b", original(tasks), "probe", "32b")
    info = model_info("32b")
    assigned = tasks[shard::4]
    with Browser() as browser:
        model = Model(info)
        proposals = []
        for t in assigned:
            rows = data[key(dict(task=t, edit=None))]
            path = folder / "menus" / (t["id"] + ".json")
            if not path.exists():
                ready = folder / "verified" / (t["id"] + ".json")
                until = time.monotonic() + 300
                while not ready.exists() and time.monotonic() < until:
                    time.sleep(1)
                menu = read(ready)
                assert menu["source"] == digest(rows)
                start = time.monotonic()
                selected, calls = choose(model, t, rows, menu["options"])
                menu.update(
                    selected=ablate(t, menu["options"], selected),
                    calls=calls,
                    editor_seconds=time.monotonic() - start,
                )
                write(path, menu)
            proposal = read(path)
            assert proposal["task"] == t and proposal["source"] == digest(rows)
            proposals.append(proposal)
            print("proposed", t["id"], len(to_screen(proposal)), flush=True)
        for p in proposals:
            run_batch(model, browser, info, folder, p["task"], to_screen(p), "screen")
        # A third independent unchanged draw lets us measure family-wise null passing
        # on all 60 predeclared seeds, with the screening parent shared by two children.
        for offset in range(0, len(assigned), 4):
            chunk = assigned[offset : offset + 4]
            run_batch(model, browser, info, folder, chunk[0], original(chunk), "null")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["verify", "author"])
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard", type=int, choices=range(4))
    a = parser.parse_args()
    tasks = seeds(CONFIG)
    if a.stage == "verify":
        build(a.folder, tasks, a.workers)
    else:
        if a.shard is None:
            parser.error("author requires --shard")
        author(a.folder, tasks, a.shard)


if __name__ == "__main__":
    main()
