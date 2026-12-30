"""Re-score original episodes, then sample shared edits and verify them in WebShop."""

import argparse
import itertools
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tgte.browser import Browser
from tgte.candidates import COST, DETAIL, offers
from tgte.core import K, N, contains, digest, instruction, load_spec, meets, passes, product, read, write
from tgte.lgte_screen import POLICIES, RESULT, RUN, SEED
from tgte.linked import listed_order
from tgte.solve import jobs_for, model_info
from tgte.study import key, save_spec

FIELDS = ("max_cents", "title", "features", "description", "option")


def purchase(frame):
    return listed_order(product(frame["asin"]), frame["options"]) if frame["done"] else None


def records(stage, policy, partial=False):
    variants = load_spec(RESULT / f"{stage}.json")["variants"]
    phase = "screen" if stage == "screen" else "eval"
    expected = {(key(j), j["repeat"]): j for j in jobs_for(variants, phase, policy)}
    grouped, cost = defaultdict(list), Counter()
    info = model_info(policy)
    for path in sorted((RUN / stage / policy).glob("*.json")):
        batch = read(path)
        assert batch["phase"] == phase and batch["model"] == info
        cost["seconds"] += batch["seconds"]
        for r in batch["rows"]:
            j = expected.pop((key(r), r["repeat"]))
            assert all(j[k] == r[k] for k in j)
            assert len(r["frames"]) == len(r["steps"]) + 1 and 0 < len(r["steps"]) <= K
            assert not any(f["done"] for f in r["frames"][:-1])
            last = r["frames"][-1]
            assert last["done"] or len(r["steps"]) == K
            assert instruction(j["task"], j["edit"]) in r["frames"][0]["obs"]
            success = passes(r["task"], purchase(last), r["edit"])
            cost["relabeled"] += int(success != r["ok"])
            if stage != "screen":
                assert success == r["ok"]
            r["ok"] = success
            grouped[key(r)].append(r)
            cost["episodes"] += 1
            cost["actions"] += len(r["steps"])
            for i, step in enumerate(r["steps"]):
                assert step["seed"] == int(digest([j["seed"], i])[:8], 16)
                for k in ("input_tokens", "output_tokens"):
                    cost[k] += step[k]
    if expected and not partial:
        raise RuntimeError(f"Missing {len(expected)} episodes from {stage}/{policy}")
    return {k: sorted(v, key=lambda x: x["repeat"]) for k, v in grouped.items() if len(v) == N}, cost


def typical(rows):
    wins = [r for r in rows if r["ok"]]
    asin = Counter(r["frames"][-1]["asin"] for r in wins).most_common(1)[0][0]
    return next(r for r in wins if r["frames"][-1]["asin"] == asin)


def search(browser, task):
    query = "search[" + " ".join(task["terms"]) + "]"
    actions = [query] + ["click[next >]"] * 4
    frames = browser.send([[0, [task, None, 233], actions]])[0]
    ranks, routes = {}, {}
    for page, f in enumerate(frames[1:], 1):
        ids = re.findall(r"\[button\] ([0-9A-Z]{10}) \[button_\]", f["obs"])
        for i, asin in enumerate(ids, 1):
            if asin not in ranks and passes(task, listed_order(product(asin), {})):
                ranks[asin] = 10 * (page - 1) + i
                routes[asin] = actions[:page] + [f"click[{asin.lower()}]"]
    return ranks, routes


def options_for(edits):
    return {e["key"]: e["value"] for e in edits if e["field"] == "option"}


def supports(asin, edits):
    p = product(asin)
    variants = {k.lower(): {v.casefold() for v in vs} for k, vs in (p.get("options") or {}).items()}
    opts = options_for(edits)
    return all(v.casefold() in variants.get(k, set()) for k, v in opts.items()) and meets(
        listed_order(p, opts), edits
    )


def boundary(task, edits, order, old, eligible):
    assert passes(task, order, edits) and not passes(task, None, edits)
    assert all(passes(task, o) and all(not meets(o, e) for e in edits) for o in old)
    assert all(passes(task, listed_order(product(a), options_for(edits)), edits) for a in eligible)
    # ASIN independence and single-predicate rejection, even if a real near miss is absent.
    assert passes(task, dict(order, asin="other"), edits)
    assert not passes(task, dict(order, cents=task["below"]), edits)
    isolated = 0
    for i, e in enumerate(edits):
        field = e["field"]
        bad = order.copy()
        if field == "max_cents":
            bad["cents"] = e["value"] + 1
        elif field == "option":
            bad["options"] = {}
        else:
            bad[field] = ""
        assert not passes(task, bad, edits)
        isolated += int(passes(task, bad, edits[:i] + edits[i + 1 :]))
    return isolated


def verify(browser, task, edits, old, eligible, routes, ranks):
    fields = Counter(e["field"] for e in edits)
    for asin in eligible:
        actions = list(routes[asin])
        actions.extend(f"click[{v.lower()}]" for v in options_for(edits).values())
        for field in DETAIL:
            if fields[field]:
                actions.extend([f"click[{field}]", "click[< prev]"])
        actions.append("click[buy now]")
        assert len(actions) <= K
        frames = browser.send([[0, [task, edits, 233], actions]])[0]
        o = purchase(frames[-1])
        if not passes(task, o, edits) or o["asin"] != asin:
            continue
        if not all(
            any(
                f["page"] == e["field"]
                and contains(f["obs"].split("[button] < Prev [button_]")[-1], e["value"])
                for f in frames
            )
            for e in edits
            if e["field"] in DETAIL
        ):
            continue
        assert instruction(task, edits) in frames[0]["obs"]
        isolated = boundary(task, edits, o, old, eligible)
        positions = [ranks[a] for a in eligible]
        simple = [fields[f] for f in FIELDS] + [
            sum(COST[e["field"]] for e in edits),
            len(eligible),
            min(positions),
            float(np.mean(positions)),
        ]
        return dict(
            edit=edits,
            eligible=eligible,
            witness=asin,
            actions=actions,
            ranks=positions,
            simple=simple,
            replay_sha256=digest(frames),
            isolated_misses=isolated,
        )
    return None


def build_one(browser, task, old):
    ranks, routes = search(browser, task)
    menu = [e for e in offers(task, routes, order_fn=listed_order) if all(not meets(o, e) for o in old)]
    accepted = {digest(e): {a for a in ranks if supports(a, [e])} for e in menu}
    picks, counts = [], {}
    for n in (1, 2):
        choices = []
        for combo in itertools.combinations(menu, n):
            fields = Counter(e["field"] for e in combo)
            if fields["max_cents"] > 1 or fields["option"] > 1:
                continue
            common = set.intersection(*(accepted[digest(e)] for e in combo))
            if common:
                choices.append((list(combo), sorted(common, key=ranks.get)))
        counts[str(n)] = len(choices)
        rng = np.random.default_rng(int(digest([SEED, task["id"], n])[:16], 16))
        for i in rng.permutation(len(choices)):
            edits, ids = choices[i]
            result = verify(browser, task, edits, old, ids, routes, ranks)
            if result:
                picks.append(result)
            if len(picks) == 2 * n:
                break
        if len(picks) < 2 * n:
            return dict(counts=counts, picks=[])
    return dict(counts=counts, picks=picks)


def build_shard(jobs):
    if not jobs:
        return
    with Browser() as browser:
        for path, task, old, source in jobs:
            out = build_one(browser, task, old)
            write(path, dict(**out, source=source))


def build(partial=False, workers=6):
    specs = load_spec(RESULT / "screen.json")["variants"]
    data, cost, screen, jobs = {}, {}, {}, []
    for p in POLICIES:
        data[p], cost[p] = records("screen", p, partial)
    for v in specs:
        if not all(key(v) in data[p] for p in POLICIES):
            break  # Only a contiguous prefix can establish the first 120 eligible parents.
        t = v["task"]
        rows = [data[p][key(v)] for p in POLICIES]
        wins = [sum(r["ok"] for r in rr) for rr in rows]
        entry = screen[t["id"]] = dict(wins=wins)
        if min(wins) < 5:
            continue
        anchors = [typical(rr) for rr in rows]
        old = [purchase(r["frames"][-1]) for r in anchors]
        entry.update(repeats=[r["repeat"] for r in anchors], asins=[o["asin"] for o in old])
        path = RUN / "menus" / (t["id"] + ".json")
        source = digest([t, old])
        if path.exists():
            assert read(path)["source"] == source
        else:
            jobs.append((path, t, old, source))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(build_shard, [jobs[i::workers] for i in range(workers)]))
    variants, verified, pool = [], {}, []
    for v in specs:
        t = v["task"]
        idx = t["id"]
        if "repeats" not in screen.get(idx, {}):
            continue
        menu = read(RUN / "menus" / (idx + ".json"))
        screen[idx]["counts"] = menu["counts"]
        if not menu["picks"]:
            continue
        pool.append(idx)
        if len(pool) <= 120:
            verified[idx] = menu["picks"]
            variants.extend(dict(task=t, edit=o["edit"]) for o in menu["picks"])
    print(
        "screened",
        len(screen),
        "joint pass",
        sum("repeats" in e for e in screen.values()),
        "verified parents",
        len(pool),
        "cost",
        cost,
    )
    if not partial or len(pool) >= 120:
        assert len(variants) == 480 and len({key(v) for v in variants}) == 480
        save_spec(RESULT / "pilot.json", variants, seed=SEED, policies=list(POLICIES))
        write(RESULT / "witnesses.json", verified)
    if not partial:
        write(
            RESULT / "selection.json", dict(screen=screen, cost=cost, pilot=pool[:120], reserve=pool[120:])
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    build(args.partial, args.workers)
