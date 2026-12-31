"""Offline grading of actual WebShop orders, without copying the product database.

Project each purchased product onto the vocabulary of the corresponding task and
all of its edits. Preserve word boundaries, so removing unrelated words cannot
create a new match. No agent, repeat, success label or prediction is stored.
"""

import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from tgte.core import contains, digest, norm, product, read
from tgte.linked import listed_order
from tgte.tte_pool import R, W, load_gzip, save_gzip

INDEX = R / "web-evidence.json.gz"
FIELDS = ("title", "features", "description")
GAP = "tteoutsideterm"


def terms(menu):
    task = menu["task"]
    phrases = set(task["terms"])
    if "title" in task:
        phrases.add(task["title"])
    for choice in menu["choices"]:
        edit = choice["edit"]
        for e in edit if isinstance(edit, list) else [edit]:
            if e["field"] in (*FIELDS, "phrase"):
                phrases.add(e["value"])
            elif e["field"] not in ("option", "max_cents"):
                raise ValueError(e["field"])
    return sorted(phrases)


def vocabulary(menu):
    words = sorted({word for phrase in terms(menu) for word in norm(phrase).split()})
    assert GAP not in words
    return [GAP, *words]


def project(order, words):
    ids = {w: i for i, w in enumerate(words)}

    def encode(text):
        result = []
        for word in norm(text).split():
            idx = ids.get(word, 0)
            if idx or (result and result[-1]):
                result.append(idx)
        if result and result[-1] == 0:
            result.pop()
        return result

    return [order["cents"], *(encode(order[f]) for f in FIELDS)]


def expand(frame, encoded, words):
    fields = {f: " ".join(words[i] for i in seq) for f, seq in zip(FIELDS, encoded[1:], strict=True)}
    return dict(asin=frame["asin"], cents=encoded[0], options=frame["options"], **fields)


def purchased(job):
    path, checksum = job
    assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum
    return {
        (r["task"]["id"], r["frames"][-1]["asin"])
        for r in load_gzip(path)["rows"]
        if r["frames"][-1]["done"]
    }


def compress(job):
    i, menu, asins = job
    words = vocabulary(menu)
    phrases = terms(menu)
    orders = {}
    for asin in sorted(asins):
        original = listed_order(product(asin), {})
        out = project(original, words)
        reduced = expand(original, out, words)
        for f in FIELDS:
            for term in phrases:
                assert contains(original[f], term) == contains(reduced[f], term)
        orders[asin] = out
    return i, orders


def build():
    menus = load_gzip(R / "web-menus.json.gz")
    batches = []
    for stage in ("base", "table", "rebase", "retest"):
        data = read(R / f"web-{stage}.json")
        assert data["menus"] == digest(menus)
        for alias, policy in data["policies"].items():
            for name, checksum in policy["files"].items():
                batches.append((W / "web" / stage / alias / name, checksum))
    by_task = defaultdict(set)
    with ProcessPoolExecutor(8) as pool:
        for purchases in pool.map(purchased, batches, chunksize=4):
            for i, asin in purchases:
                by_task[i].add(asin)
        assert set(by_task).issubset(menus)
        print(len(batches), "verified batches,", sum(map(len, by_task.values())), "task-product pairs")
        products = dict(pool.map(compress, [(i, m, by_task[i]) for i, m in menus.items()]))
    save_gzip(INDEX, dict(menus=digest(menus), products=products))
    print(INDEX, INDEX.stat().st_size, "bytes")


@lru_cache(maxsize=1)
def evidence_index():
    menus = load_gzip(R / "web-menus.json.gz")
    data = load_gzip(INDEX)
    assert data["menus"] == digest(menus) and data["products"].keys() == menus.keys()
    return {i: (vocabulary(menu), data["products"][i]) for i, menu in menus.items()}


def offline_purchase(task_id, frame):
    if not frame["done"]:
        return None
    words, orders = evidence_index()[task_id]
    return expand(frame, orders[frame["asin"]], words)


if __name__ == "__main__":
    build()
