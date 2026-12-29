"""Audit whether list/detail edits agree beyond the search results, for title-constrained tasks."""

import argparse
from collections import defaultdict
from pathlib import Path

import orjson

from tgte.core import contains, db, digest, meets, norm, order, passes, read, write


def check(folder, menu_subdir="menus"):
    menus = [read(p) for p in sorted((folder / menu_subdir).glob("*.json"))]
    pairs = []
    for menu in menus:
        assert menu["task"]["title"]
        valid = [o for o in menu["options"] if o["valid"]]
        for x in valid:
            for y in valid:
                if x["edit"]["field"] not in ("title", "max_cents") or y["edit"]["field"] not in (
                    "features",
                    "description",
                ):
                    continue
                if x["eligible_in_search"] == y["eligible_in_search"]:
                    pairs.append(
                        dict(
                            task=menu["task"],
                            left=x["edit"],
                            right=y["edit"],
                            within_search=len(x["eligible_in_search"]),
                        )
                    )
    count = 0
    by_id = {p["task"]["id"]: p["task"] for p in pairs}
    found = {(p["task"]["id"], digest(p[side])): set() for p in pairs for side in ("left", "right")}
    first = defaultdict(list)
    edits = defaultdict(dict)
    for task in by_id.values():
        first[norm(task["title"]).split()[0]].append(task)
    for pair in pairs:
        for side in ("left", "right"):
            edit = pair[side]
            edits[pair["task"]["id"]][digest(edit)] = edit
    for (doc,) in db().execute("SELECT doc FROM products"):
        count += 1
        p = orjson.loads(doc)
        # A match must contain the first normalized title word. This prefilter never
        # drops a match, even for multi-word titles or titles with punctuation.
        for t in (t for word in set(norm(p["Title"]).split()) for t in first.get(word, ())):
            if not contains(p["Title"], t["title"]):
                continue
            o = order(p, {})
            if not passes(t, o):
                continue
            for code, edit in edits[t["id"]].items():
                if meets(o, edit):
                    found[t["id"], code].add(p["asin"])
    for pair in pairs:
        task = pair.pop("task")
        left, right = [found[task["id"], digest(pair[side])] for side in ("left", "right")]
        pair.update(
            id=task["id"],
            left_count=len(left),
            right_count=len(right),
            overlap=len(left & right),
            same_catalog_set=left == right,
        )
    return dict(products=count, pairs=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--menus", choices=("menus", "verified"), default="menus")
    args = p.parse_args()
    stats = check(args.folder, args.menus)
    write(args.out / "pairs.json", stats)
    print(
        stats["products"],
        "products,",
        len(stats["pairs"]),
        "pairs,",
        sum(x["same_catalog_set"] for x in stats["pairs"]),
        "equal",
    )
