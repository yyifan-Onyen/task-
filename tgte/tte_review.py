"""Draw a deterministic, outcome-blind WebShop witness audit and reproduce the ratings tally."""

import argparse
from collections import Counter

from tgte.core import contains, digest, product, read, sentence, write
from tgte.linked import listed_order
from tgte.tte_panel import Panel
from tgte.tte_pool import SEED, R


def sample():
    p = Panel.open("web")
    for i in sorted(p.ids, key=lambda x: digest(["audit", SEED, x]))[:60]:
        j = min(range(p.width), key=lambda k: digest([SEED, i, k, "witness"]))
        m = p.menus[i]
        yield i, j, m["task"], m["choices"][j]


def examples():
    for i, j, t, c in sample():
        o = listed_order(product(c["witness"]), {})
        print(
            i,
            j,
            t["original"].split(", and price lower")[0],
            "|",
            sentence(c["edit"]),
            "|",
            o["title"][:230],
        )
        for term in t["terms"]:
            if not contains(o["title"], term):
                for f in ("features", "description"):
                    if contains(o[f], term):
                        k = max(0, o[f].lower().find(term) - 32)
                        print("  ", term, o[f][k : k + 85].replace("\n", " "))
                        break


def summarize():
    labels = read(R / "web-ratings.json")
    rows = []
    for i, j, t, c in sample():
        label, note = labels[i]
        assert label in ("conflict", "unclear", "consistent")
        assert (label == "consistent") or note
        rows.append(dict(parent=i, j=j, witness=c["witness"], rating=label, reason=note))
    assert set(labels) == {r["parent"] for r in rows}
    write(R / "web-review.json", dict(sample=rows, counts=Counter(r["rating"] for r in rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--examples", action="store_true")
    if p.parse_args().examples:
        examples()
    else:
        summarize()
