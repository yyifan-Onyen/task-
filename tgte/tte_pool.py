"""Build the WebShop TTE panel using public instructions and the shop only."""

import argparse
import gzip
import itertools
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tgte.browser import Browser
from tgte.candidates import offers
from tgte.core import contains, digest, goals, norm, passes, product, read, seeds, write
from tgte.lgte_audit import near_miss
from tgte.lgte_pool import options_for, purchase, search, supports, verify
from tgte.linked import listed_order

R = Path("results/tte")
W = Path("runs/tte")
SEED = 20261230


def save_gzip(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    if path.exists():
        if gzip.decompress(path.read_bytes()) != data:
            raise ValueError(f"{path} already locked with different content")
        return
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(data)


def load_gzip(path):
    with gzip.open(path) as f:
        return json.load(f)


def source():
    # Keep a shareable copy so recreating a menu never needs prior solver output.
    path = R / "web-instructions.json"
    if not path.exists():
        files = ["configs/expanded.json", "runs/linktask/extra.json", "runs/linktask/extension.json"]
        tasks = [t for f in files for t in seeds(f) if "title" in t]
        config = {t["id"]: {k: t[k] for k in ("terms", "title", "navigation")} for t in tasks}
        write(path, config)
    tasks = seeds(path)
    assert len({goals()[int(t["id"])]["asin"] for t in tasks}) == len(tasks)
    return sorted(tasks, key=lambda t: digest([SEED, "tte-web", t["id"]]))


def candidate_groups(task, ranks):
    menu = offers(task, ranks, limit=14, order_fn=listed_order)
    stop = set("the a an with for from is of and your in to on or by at this it".split())
    menu = [
        e
        for e in menu
        if e["field"] in ("max_cents", "option")
        or (
            e["value"].split()[0] not in stop
            and e["value"].split()[-1] not in stop
            and not contains(task["title"], e["value"])
        )
    ]
    accepted = {digest(e): {a for a in ranks if supports(a, [e])} for e in menu}
    # Each public requirement rules out a valid order in the fixed search.
    menu = [e for e in menu if 0 < len(accepted[digest(e)]) < len(ranks) or e["field"] == "option"]
    groups = defaultdict(list)
    for n in (1, 2):
        for combo in itertools.combinations(menu, n):
            fields = tuple(sorted(e["field"] for e in combo))
            if fields.count("max_cents") > 1 or fields.count("option") > 1:
                continue
            eligible = set.intersection(*(accepted[digest(e)] for e in combo))
            if eligible:
                groups[fields].append((list(combo), sorted(eligible, key=ranks.get)))
    for group in groups.values():
        group.sort(key=lambda q: digest([SEED, task["id"], q[0]]))
    return groups


def diverse(groups, task):
    # Round-robin over single and double edits and the field multisets within each.
    queues = []
    for n in [1, 2]:
        kinds = sorted((k for k in groups if len(k) == n), key=lambda k: digest([task["id"], k]))
        queues.append([v for row in itertools.zip_longest(*(groups[k] for k in kinds)) for v in row if v])
    for row in itertools.zip_longest(*queues):
        yield from (v for v in row if v)


def build(browser, task):
    ranks, routes = search(browser, task)
    choices = []
    if len(ranks) < 2:
        return None
    groups = candidate_groups(task, ranks)
    if sum(map(len, groups.values())) < 20:
        return None
    base = next(iter(ranks))
    actions = routes[base] + ["click[buy now]"]
    frames = browser.send([[0, [task, None, 233], actions]])[0]
    assert passes(task, purchase(frames[-1]))
    for edits, eligible in diverse(groups, task):
        row = verify(browser, task, edits, [], eligible, routes, ranks)
        if not row:
            continue
        order = listed_order(product(row["witness"]), options_for(edits))
        if not all(near_miss(task, edits, order, j) for j in range(len(edits))):
            continue
        assert any(not passes(task, listed_order(product(a), {}), edits) for a in ranks)
        choices.append(row)
        if len(choices) == 20:
            return dict(
                task=task,
                original_actions=actions,
                original_sha256=digest(frames),
                ranks=ranks,
                choices=choices,
            )
    return None


def shard(tasks):
    with Browser() as browser:
        for task in tasks:
            path = W / "web-menu" / (task["id"] + ".json")
            if not path.exists():
                write(path, build(browser, task))
            print(task["id"], bool(read(path)), flush=True)


def collect(tasks):
    menus, used = {}, set()
    for task in tasks:
        m = read(W / "web-menu" / (task["id"] + ".json"))
        key = tuple(sorted(norm(" ".join(task["terms"])).split()))
        if m and key not in used:
            assert m["task"] == task
            used.add(key)
            menus[task["id"]] = m
    print("available", len(menus), flush=True)
    assert len(menus) >= 200
    chosen = dict(list(menus.items())[:200])
    save_gzip(R / "web-menus.json.gz", chosen)
    print(Counter(m["task"]["category"] for m in chosen.values()))
    print(
        Counter(
            "+".join(sorted(e["field"] for e in c["edit"])) for m in chosen.values() for c in m["choices"]
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    tasks = source()
    print("instructions", len(tasks), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(shard, [tasks[i :: args.workers] for i in range(args.workers)]))
    collect(tasks)
