"""Recheck the manually chosen, fixed two-word pairs against the full eligible catalog."""

from tgte.browser import Browser
from tgte.candidates import search, verify
from tgte.core import contains, digest, meets, order, product, read, seeds, write
from tgte.expanded import CONFIG, FOLDER
from tgte.study import groups, key, original


def validate(folder=FOLDER):
    review = read("configs/reviewed-pairs.json")
    catalog = read(folder / "catalog.json")
    tasks = seeds(CONFIG)
    data = groups(folder / "probe/32b", original(tasks), "probe", "32b")
    matches = []
    with Browser() as browser:
        for v in original(tasks):
            task = v["task"]
            tid = task["id"]
            if tid not in review:
                continue
            title, field, phrase = review[tid]
            assert field in ("description", "features")
            assert all(len(s.split()) == 2 and not contains(task["original"], s) for s in (title, phrase))
            edits = [dict(field="title", value=title), dict(field=field, value=phrase)]
            orders = [order(product(a), {}) for a in catalog["qualified"][tid]]
            left, right = [[o["asin"] for o in orders if meets(o, e)] for e in edits]
            assert left and left == right, (tid, left, right)
            assert all(not contains(product(a)["Title"], phrase) for a in left)
            rows = data[key(v)]
            routes = search(browser, task)
            x, y = [verify(browser, task, rows, routes, e) for e in edits]
            assert x["valid"] and y["valid"] and x["eligible_in_search"] == y["eligible_in_search"], (
                tid,
                x,
                y,
            )
            matches.append(dict(id=tid, eligible=left, source=digest(rows), left=x, right=y))
    assert len(matches) == len(review) == 20
    write(
        folder / "matched.json",
        dict(products=catalog["products"], catalog_sha256=digest(catalog), matches=matches),
    )
    print(len(matches), "reviewed pairs rechecked", flush=True)


if __name__ == "__main__":
    validate()
