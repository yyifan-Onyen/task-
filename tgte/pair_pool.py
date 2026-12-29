"""Enumerate list/detail two-word phrase pairs for a separate, manually reviewed control."""

import re
from collections import defaultdict

from tgte.core import contains, digest, norm, order, product, read, seeds, write
from tgte.expanded import CONFIG, FOLDER
from tgte.study import groups, key, original

STOP = set(
    """with the you your into this that its our can has are not and any from have more only for
          which without all when but will make may new who they them use these than every let was been
          about one many very these each other also help please perfect like over both such just after keep
          times best per here whether what their some while pack size set out most more made too""".split()
)


def phrases(text):
    words = norm(text).split()
    return {
        a + " " + b
        for a, b in zip(words, words[1:])
        if a not in STOP
        and b not in STOP
        and re.fullmatch(r"[a-z]{3,15}", a)
        and re.fullmatch(r"[a-z]{3,15}", b)
    }


def pool(task, ids, routes, bought):
    by_field = {f: defaultdict(set) for f in ("title", "features", "description")}
    for a in list(routes) + sorted(set(ids).difference(routes)):
        p = order(product(a), {})
        for f, idx in by_field.items():
            for phrase in phrases(p[f]):
                if f == "title" or a in routes or phrase in idx:
                    idx[phrase].add(a)
    sides = defaultdict(lambda: [[], []])
    for f, idx in by_field.items():
        for phrase, asins in idx.items():
            if (
                not set(routes).intersection(asins)
                or not bought.difference(asins)
                or contains(task["original"], phrase)
            ):
                continue
            if f != "title" and asins.intersection(by_field["title"].get(phrase, ())):
                continue
            sides[tuple(sorted(asins))][f != "title"].append(dict(field=f, value=phrase))
    result = []
    for asins, (left, right) in sides.items():
        if not (left and right):
            continue
        result.append(dict(asins=asins, left=sorted(left, key=digest), right=sorted(right, key=digest)))
    return sorted(result, key=lambda r: (-len(r["asins"]), digest(r)))


def main():
    tasks = seeds(CONFIG)
    data = groups(FOLDER / "probe/32b", original(tasks), "probe", "32b")
    catalog = read(FOLDER / "catalog.json")["qualified"]
    out = {}
    for v in original(tasks):
        task = v["task"]
        tid = task["id"]
        menu = read(FOLDER / "verified" / (tid + ".json"))
        bought = {r["frames"][-1]["asin"] for r in data[key(v)] if r["ok"]}
        if not bought:
            continue
        opts = pool(task, catalog[tid], menu["search_ids"], bought)
        if opts:
            out[tid] = opts
    write(FOLDER / "pair-options.json", out)
    print(len(out), "seeds with same-set pairs")


if __name__ == "__main__":
    main()
