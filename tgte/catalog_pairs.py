"""Separate strict matched-page control. No solver performance enters pair selection."""

import argparse
from collections import defaultdict
from pathlib import Path

import orjson

from tgte.browser import Browser
from tgte.candidates import COST, offers, search, verify
from tgte.core import contains, db, digest, norm, order, passes, product, read, seeds, write
from tgte.expanded import CONFIG
from tgte.study import groups, key, original


def catalog(tasks):
    index = defaultdict(list)
    for t in tasks:
        index[norm(t["title"]).split()[0]].append(t)
    qualified = defaultdict(list)
    count = 0
    for (doc,) in db().execute("SELECT doc FROM products"):
        count += 1
        p = orjson.loads(doc)
        for word in set(norm(p["Title"]).split()):
            for task in index.get(word, ()):
                if contains(p["Title"], task["title"]) and passes(task, order(p, {})):
                    qualified[task["id"]].append(p["asin"])
    return dict(products=count, qualified={k: sorted(v) for k, v in qualified.items()})


def equal_sets(task, asins, routes, rows):
    """Match all uncapped menu values, keeping the main experiment's menu unchanged."""
    products = [order(product(a), {}) for a in asins]
    titles = {o["asin"]: norm(o["title"]) for o in products}
    texts = {f: [" " + norm(o[f]) + " " for o in products] for f in ("features", "description", "title")}
    bought = {row["frames"][-1]["asin"] for row in rows if row["ok"]}
    assert bought <= set(asins) and set(routes) <= set(asins)
    sides = defaultdict(lambda: [[], []])
    for e in offers(task, routes, limit=None):
        field = e["field"]
        if field == "option":
            continue
        if field == "max_cents":
            eligible = tuple(o["asin"] for o in products if o["cents"] <= e["value"])
        else:
            phrase = " " + norm(e["value"]) + " "
            eligible = tuple(a for a, text in zip(asins, texts[field], strict=True) if phrase in text)
        if not (bought.difference(eligible) and set(routes).intersection(eligible)):
            continue
        detail = COST[field] == 2
        if detail and any(contains(titles[a], e["value"]) for a in eligible):
            continue
        sides[eligible][detail].append(e)
    pairs = []
    for ids, (left, right) in sides.items():
        for left_edit in left:
            for right_edit in right:
                pairs.append((ids, left_edit, right_edit))
    # Prefer broad sets and title/phrase comparisons. Resolve ties without reading B.
    return sorted(pairs, key=lambda x: (-len(x[0]), x[1]["field"] != "title", digest([task["id"], x])))


def match(folder, tasks, dbinfo):
    data = groups(folder / "probe/32b", original(tasks), "probe", "32b")
    matches = []
    n_pairs = 0
    with Browser() as browser:
        for v in original(tasks):
            task = v["task"]
            rows = data[key(v)]
            if not any(row["ok"] for row in rows):
                continue
            routes = search(browser, task)
            pairs = equal_sets(task, dbinfo["qualified"][task["id"]], routes, rows)
            n_pairs += len(pairs)
            for ids, left_edit, right_edit in pairs:
                left, right = [verify(browser, task, rows, routes, e) for e in (left_edit, right_edit)]
                if left["valid"] and right["valid"]:
                    assert left["eligible_in_search"] == right["eligible_in_search"]
                    matches.append(
                        dict(id=task["id"], left=left, right=right, eligible=list(ids), source=digest(rows))
                    )
                    print(task["id"], len(ids), left_edit, right_edit, flush=True)
                    break
    return dict(
        products=dbinfo["products"], catalog_sha256=digest(dbinfo), equal_pairs=n_pairs, matches=matches
    )


def main(folder):
    tasks = seeds(CONFIG)
    writes = folder / "catalog.json"
    if not writes.exists():
        write(writes, catalog(tasks))
    result = match(folder, tasks, read(writes))
    write(folder / "attribute-pairs.json", result)
    print(result["equal_pairs"], "pairs on", len(result["matches"]), "seeds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
