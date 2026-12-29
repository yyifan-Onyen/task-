"""Form a seed pool using only the public catalog and previous split IDs, never solver outcomes."""

from collections import Counter
from pathlib import Path

from tgte.browser import Browser
from tgte.candidates import offers, search
from tgte.core import contains, goals, product, read, seeds, write


def main():
    out = Path("runs/tgte/expanded")
    old = {
        goals()[int(k)]["asin"] for label in ("pilot", "diagnostic") for k in read(f"configs/{label}.json")
    }
    entries = {}
    for line in Path("configs/seed-pool.txt").read_text().splitlines():
        key, words = line.split(" ", 1)
        terms = words.split("|")
        if goals()[int(key)]["asin"] in old:
            raise ValueError(key)
        entries[key] = dict(terms=terms, title=terms[0], navigation="verify-v1")
    write(out / "pool.json", entries)
    tasks = seeds(out / "pool.json")
    counts = Counter()
    eligible = []
    with Browser() as browser:
        for t in tasks:
            routes = search(browser, t)
            options = offers(t, routes)
            fields = {e["field"] for e in options}
            if (
                len(routes) < 3
                or not (fields & {"description", "features"})
                or not (fields & {"title", "max_cents"})
            ):
                continue
            visible = sum(all(contains(product(a)["Title"], v) for v in t["terms"]) for a in routes)
            eligible.append(
                dict(
                    id=t["id"],
                    category=t["category"],
                    products=len(routes),
                    visible=visible,
                    edits=len(options),
                    fields=sorted(fields),
                )
            )
            counts[t["category"]] += 1
            print(t["id"], t["category"], t["terms"], len(routes), visible, flush=True)
    write(out / "eligible.json", eligible)
    chosen = sample(entries, eligible, "verify-v2")
    assert list(chosen.items()) == list(read("configs/expanded.json").items())
    print(counts, len(chosen), "seeds reproduced")


def sample(pool, eligible, navigation):
    """Match the counts of tasks with frequent/rare title evidence within each category."""
    from tgte.core import digest

    selected = []
    for category, n in {"beauty": 15, "electronics": 15, "fashion": 6, "garden": 12, "grocery": 12}.items():
        for flag, size in ((True, n // 2), (False, n - n // 2)):
            options = [
                t["id"]
                for t in eligible
                if t["category"] == category and (t["visible"] * 2 >= t["products"]) == flag
            ]
            if len(options) < size:
                raise RuntimeError(f"Pool too small for {category} {flag}")
            selected.extend(sorted(options, key=lambda k: digest([233, k]))[:size])
    return {
        k: dict(pool[k], navigation=navigation) for k in sorted(selected, key=lambda k: digest([234, k]))
    }


if __name__ == "__main__":
    main()
