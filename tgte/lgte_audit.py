"""Independent boundary and replay checks on the frozen WebShop pilot."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from tgte.browser import Browser
from tgte.core import K, contains, digest, instruction, load_spec, passes, product, read, write
from tgte.lgte_pool import options_for, purchase
from tgte.lgte_screen import POLICIES, RESULT, RUN
from tgte.linked import listed_order


def near_miss(task, edits, order, index):
    """Construct an order satisfying every predicate except one, if logically possible."""
    remain = edits[:index] + edits[index + 1 :]
    e = edits[index]
    f = e["field"]
    other = dict(order)
    if f == "max_cents":
        other["cents"] = e["value"] + 1
    elif f == "option":
        other["options"] = {}
    else:
        keep = [r["value"] for r in remain if r["field"] == f]
        if f == "title" and "title" in task:
            keep.append(task["title"])
        other[f] = " zzseparator ".join(keep)
        alt = "features" if f == "description" else "description"
        other[alt] += " zzseparator " + " zzseparator ".join(task["terms"])
        if any(contains(v, e["value"]) for v in keep):
            return False
    assert passes(task, other, remain) and not passes(task, other, edits)
    return True


def boundary_check():
    checks = Counter()
    witnesses = read(RESULT / "witnesses.json")
    variants = load_spec(RESULT / "pilot.json")["variants"]
    exceptions = []
    for i, v in enumerate(variants):
        t, edits = v["task"], v["edit"]
        w = witnesses[t["id"]][i % 4]
        assert edits == w["edit"] and w["witness"] in w["eligible"]
        checks["multiple_products"] += int(len(w["eligible"]) > 1)
        for a in w["eligible"]:
            o = listed_order(product(a), options_for(edits))
            assert passes(t, o, edits)
            checks["valid_orders"] += 1
        assert not passes(t, None, edits)
        checks["empty"] += 1
        ok = [near_miss(t, edits, o, j) for j in range(len(edits))]
        assert any(ok)
        checks["isolated"] += sum(ok)
        if not all(ok):
            exceptions.append(dict(id=t["id"], edits=edits, tested=ok))
    print(checks, exceptions)
    write(RESULT / "boundaries.json", dict(tests=checks, implied=exceptions))


def replay_batch(browser, batch):
    # Reuse the original slot numbers, which determine the native home page labels.
    commands = [
        [i, [r["task"], r["edit"], r["seed"]], [s["action"] for s in r["steps"]]]
        for i, r in enumerate(batch["rows"])
    ]
    frames = browser.send(commands)
    checks = Counter()
    for r, traj in zip(batch["rows"], frames, strict=True):
        assert traj == r["frames"], (r["task"]["id"], r["seed"])
        assert instruction(r["task"], r["edit"]) in traj[0]["obs"]
        assert traj[-1]["done"] or len(traj) == K + 1
        o = purchase(traj[-1])
        fresh = passes(r["task"], o, r["edit"])
        if r["edit"] is not None:
            assert fresh == r["ok"]
        checks["replays"] += 1
        checks["steps"] += len(traj) - 1
        checks["relabeled"] += int(fresh != r["ok"])
        checks["successes"] += int(fresh)
    return checks


def replay_files(files):
    with Browser() as browser:
        for path, target in files:
            batch = read(path)
            check = replay_batch(browser, batch)
            write(target, dict(check=check, sha256=digest(batch["rows"])))


def replay(stage, workers, partial):
    counts, work = {}, []
    for p in POLICIES:
        paths = sorted((RUN / stage / p).glob("*.json"))
        counts[p] = [(path, RUN / "audit" / stage / p / path.name) for path in paths]
        work.extend((src, out) for src, out in counts[p] if not out.exists())
    if work:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(replay_files, [work[i::workers] for i in range(min(workers, len(work)))]))
    report = {}
    for p, paths in counts.items():
        total = Counter()
        hashes = []
        for src, out in paths:
            audit = read(out)
            assert digest(read(src)["rows"]) == audit["sha256"]
            hashes.append(audit["sha256"])
            total.update(audit["check"])
        if not partial:
            assert total["replays"] == (338 if stage == "screen" else 480) * 8
        report[p] = dict(totals=total, batch_hashes=hashes)
        print(stage, p, total)
    if not partial:
        write(RESULT / f"replay-{stage}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["screen", "pilot", "boundaries"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.stage == "boundaries":
        boundary_check()
    else:
        replay(args.stage, args.workers, args.partial)
