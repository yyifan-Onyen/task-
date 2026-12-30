"""Reconstruct LinkTask's selection data from 8B originals and public five-page searches."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from tgte.browser import Browser
from tgte.candidates import search
from tgte.core import N, digest, passes, product, read, seeds, write
from tgte.linked import listed_order, upper_price
from tgte.solve import jobs_for
from tgte.study import original

RUN = Path("runs/linktask")
RESULT = Path("results/linktask")
BASE = Path("configs/expanded.json")
OLD = Path("runs/tgte/expanded/eval/8b")


def extra():
    pool = {}
    old = read(BASE)
    for line in Path("configs/seed-pool.txt").read_text().splitlines():
        key, words = line.split(" ", 1)
        if key not in old:
            terms = words.split("|")
            pool[key] = dict(terms=terms, title=terms[0], navigation="verify-v2")
    for key, terms in read("configs/diagnostic.json").items():
        pool[key] = dict(terms=terms, navigation="verify-v2")
    write(RUN / "extra.json", pool)
    seeds(RUN / "extra.json")


def originals(path, config, phase):
    tasks = seeds(config)
    expected = {(j["task"]["id"], j["repeat"]): j for j in jobs_for(original(tasks), phase, "8b")}
    by_id = defaultdict(list)
    cost = Counter()
    for file in sorted(path.glob("*.json")):
        batch = read(file)
        assert batch["phase"] == phase and batch["model"]["policy"] == "8b"
        rows = [r for r in batch["rows"] if r["edit"] is None]
        if not rows:
            continue
        cost["seconds"] += batch["seconds"] * len(rows) / len(batch["rows"])
        for r in rows:
            key = r["task"]["id"]
            job = expected.pop((key, r["repeat"]))
            assert all(r[k] == v for k, v in job.items())
            frame = r["frames"][-1]
            purchase = listed_order(product(frame["asin"]), frame["options"]) if frame["done"] else None
            r["ok"] = passes(r["task"], purchase)
            by_id[key].append(r)
            cost["episodes"] += 1
            for step in r["steps"]:
                for k in ("input_tokens", "output_tokens"):
                    cost[k] += step[k]
    if expected:
        raise RuntimeError(f"Missing {len(expected)} original trials in {path}")
    return tasks, by_id, cost


def select(browser, task, rows):
    assert len(rows) == N
    routes = search(browser, task, order_fn=listed_order)
    choices = {a: upper_price(product(a)) for a in routes}
    typical = [r["frames"][-1]["asin"] for r in sorted(rows, key=lambda x: x["repeat"]) if r["ok"]]
    result = dict(task=task, wins=len(typical), products=len(choices), prices=len(set(choices.values())))
    if result["prices"] < 2 or len(typical) < 5:
        return result
    for asin in choices:
        assert passes(task, listed_order(product(asin), {}))
    costs = [upper_price(product(a)) for a in typical]
    low = min(choices.values())
    result.update(
        minimum=low,
        reference=max(low, median(costs)),
        typical=costs,
        bought=typical,
        choices=choices,
        routes=routes,
    )
    return result


def selection(sources):
    eligible = []
    summary = {}
    with Browser() as browser:
        for label, path, config, phase in sources:
            tasks, data, cost = originals(path, config, phase)
            group = [select(browser, task, data[task["id"]]) for task in tasks]
            passed = [r for r in group if "choices" in r]
            summary[label] = dict(
                cost=cost,
                tasks=len(tasks),
                eligible=len(passed),
                wins5=sum(r["wins"] >= 5 for r in group),
                varied=sum(r["prices"] >= 2 for r in group),
                source_sha256=digest(data),
            )
            print(label, summary[label])
            eligible.extend(passed)
            write(RUN / f"selection-{label}.json", group)
    assert len({r["task"]["id"] for r in eligible}) == len(eligible)
    write(RUN / "eligible.json", eligible)
    write(RESULT / "screen.json", summary)


def sources():
    specs = [("expanded", OLD, BASE, "eval"), ("extra", RUN / "screen", RUN / "extra.json", "probe")]
    return specs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["extra", "select"])
    args = p.parse_args()
    if args.step == "extra":
        extra()
    else:
        selection(sources())
