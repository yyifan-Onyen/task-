"""Can a solved WebShop task be tightened so the old order fails but another product still fits?

Run: scripts/env_python.sh webshop scripts/pilot/edit_feasibility.py
"""

import collections
import glob
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/webshop_src"), str(ROOT / "data/ws_packages")]
import numpy as np  # noqa: E402
from pyserini.search.lucene import LuceneSearcher  # noqa: E402
from web_agent_site.engine.goal import get_attribute_reward, get_option_reward, get_type_reward  # noqa: E402

from tgte.native import ShopProducts  # noqa: E402

G = json.load(open(ROOT / "data/webshop/goals.json"))
S = C = None


def init():
    global S, C
    S = LuceneSearcher(str(ROOT / "data/webshop/indexes"))
    C = ShopProducts()


seeds = {}
for m in ("4b", "8b"):
    for f in sorted(glob.glob(str(ROOT / f"runs/{m}/webshop/train/*.json.gz"))):
        for e in json.load(gzip.open(f)):
            if e["steps"][-1]["state"]["success"] and e["task"]["id"] not in seeds:
                p = e["steps"][-1]["state"]["progress"]
                seeds[e["task"]["id"]] = (p[1], p[2])


def vals(p):
    return [v for vs in (p.get("options") or {}).values() for v in vs]


def fits(p, price, g, extra=None):
    if g["price_upper"] > 0 and price > g["price_upper"]:
        return False
    if get_type_reward(p, g)["r_type"] < 1:
        return False
    if get_attribute_reward(p, g)[0] < 1:
        return False
    if g["goal_options"] and get_option_reward(vals(p), g["goal_options"])[0] < 1:
        return False
    return True


def has_attr(p, a):
    return get_attribute_reward(p, {"attributes": [a]})[0] == 1


def has_opt(p, o):
    return get_option_reward(vals(p), [o])[0] == 1


def one(item):
    t, (kw, asin) = item
    cnt = collections.Counter()
    g = G[int(t)]
    q = " ".join(kw) if isinstance(kw, list) else kw
    asin = asin.upper()
    x = C[asin]
    px = C.get(asin)
    ids = [json.loads(S.doc(h.docid).raw())["id"] for h in S.search(q, k=50)]
    alts = []
    for a in ids:
        if a == asin or a not in C:
            continue
        p = C[a]
        if fits(p, C.get(a), g):
            alts.append((a, p, C.get(a)))
    n = len(alts)
    if not alts:
        return n, cnt
    cnt["has alternative"] += 1
    kinds = set()
    pair = False
    if min(c for *_, c in alts) < px:
        kinds.add("price (list page)")
    E = {}
    for a, p, c in alts:
        for at in p["Attributes"]:
            if at and not has_attr(x, at):
                E.setdefault(("attr", at), None)
        for cat, vs in (p.get("options") or {}).items():
            for v in vs[:12]:
                if not has_opt(x, v):
                    E.setdefault(("opt", v), None)
    for k, v in list(E)[:400]:
        T = [i for i, (a, p, c) in enumerate(alts) if (has_attr(p, v) if k == "attr" else has_opt(p, v))]
        if not T:
            continue
        if k == "opt":
            kinds.add("option (product page)")
        else:
            hidden = [i for i in T if v not in alts[i][1]["Title"].lower()]
            kinds.add(
                "attribute, not in title (product/detail page)"
                if len(hidden) == len(T)
                else "attribute, in a title (list page)"
            )
        rest = [px] + [c for i, (_, _, c) in enumerate(alts) if i not in T]
        if max(alts[i][2] for i in T) < min(rest):
            pair = True
    for k in kinds:
        cnt[k] += 1
    if pair:
        cnt["matched pair: price vs hidden edit, same feasible set"] += 1
    return n, cnt


if __name__ == "__main__":
    from multiprocessing import get_context

    print("seeds solved by 4B or 8B at least once", len(seeds))
    with get_context("spawn").Pool(6, initializer=init) as pool:
        R = pool.map(one, list(seeds.items()), chunksize=4)
    nalt = [r[0] for r in R]
    cnt = sum((r[1] for r in R), collections.Counter())
    n = len(seeds)
    print("alternatives in top-50: median", np.median(nalt), "mean %.1f" % np.mean(nalt))
    for k, v in cnt.most_common():
        print("%-60s %4d  %.1f%%" % (k, v, 100 * v / n))
