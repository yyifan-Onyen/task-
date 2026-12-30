"""Generate and validate ordered bundles before any model sees them."""

import argparse
import itertools
import math
import random
from collections import Counter
from fractions import Fraction
from statistics import median

from tgte.browser import Browser
from tgte.core import K, digest, product, read, write
from tgte.link_pool import RESULT, RUN
from tgte.linked import grade, listed_order, question, score

SEED = 20261229
PILOT = ("separate", "join", "link")
MAIN = ("separate", "join", "loose", "split", "link")


def budget(group, level, catalog=False):
    """Floor the joint price once, distribute residual cents by largest remainder."""
    exact = []
    for item in group:
        ref = Fraction(median(item["choices"].values()) if catalog else item["reference"])
        exact.append(ref - level * (ref - item["minimum"]))
    total = math.floor(sum(exact))
    split = [math.floor(x) for x in exact]
    rank = sorted(range(len(group)), key=lambda i: split[i] - exact[i])
    for i in rank[: total - sum(split)]:
        split[i] += 1
    return total, split


def count_at_most(lists, cap):
    sums = Counter({0: 1})
    for costs in lists:
        nxt = Counter()
        for a, n in sums.items():
            for b in costs:
                if a + b <= cap:
                    nxt[a + b] += n
        sums = nxt
    return sum(sums.values())


def compute(group, level, catalog=False):
    total, split = budget(group, level, catalog)
    if sum(t["reference"] for t in group) <= sum(t["minimum"] for t in group):
        return None
    ids = set()
    for t in group:
        available = set(t["choices"]).union(t["bought"])
        if ids.intersection(available):
            return None
        ids.update(available)
    typical = [t["typical"] for t in group]
    n = math.prod(map(len, typical))
    over = n - count_at_most(typical, total)
    if over * 2 < n:
        return None
    listings = [t["choices"] for t in group]
    feasible = count_at_most([p.values() for p in listings], total)
    if feasible < 2:
        return None
    return dict(
        total=total,
        caps=split,
        over=over,
        combinations=n,
        feasible=feasible,
        split_feasible=math.prod(sum(c <= cap for c in p.values()) for p, cap in zip(listings, split)),
    )


def draw(pool, count, level, seed=SEED, k=2):
    rest = list(pool)
    random.Random(seed).shuffle(rest)
    groups = []
    while len(rest) >= k and len(groups) < count:
        first = rest.pop()
        for others in itertools.combinations(reversed(rest), k - 1):
            group = [first, *others]
            if compute(group, level):
                for item in others:
                    rest.remove(item)
                groups.append(group)
                break
    if len(groups) != count:
        raise ValueError(f"Only {len(groups)} valid groups, need {count}")
    return groups


def variants(group, info, arms):
    tasks = [t["task"] for t in group]
    key = "+".join(t["id"] for t in tasks)
    for arm in arms:
        if arm == "separate":
            for i, t in enumerate(tasks):
                yield dict(group=key, arm=f"separate-{i + 1}", tasks=[t])
        else:
            spec = dict(group=key, arm=arm, tasks=tasks)
            if arm == "link":
                spec["total"] = info["total"]
            elif arm == "loose":
                spec["total"] = sum(t["below"] - 1 for t in tasks)
            elif arm == "split":
                spec["caps"] = info["caps"]
            elif arm != "join":
                raise ValueError(arm)
            yield spec


def verify(browser, group, spec):
    if spec.get("cheaper"):
        left, right = group
        choices = (
            (a, b) for a, pa in left["choices"].items() for b, pb in right["choices"].items() if pb < pa
        )
        pairs = sorted(choices, key=lambda x: left["choices"][x[0]] + right["choices"][x[1]])
        cheapest, alt = map(list, pairs[:2])
    else:
        # The cheapest known combination and an independent alternative.
        ordered = [sorted(t["choices"], key=t["choices"].get) for t in group]
        cheapest = [p[0] for p in ordered]
        alt = next(
            cheapest[:i] + [p[1]] + cheapest[i + 1 :]
            for i, p in enumerate(ordered)
            if sum(t["minimum"] for t in group) - group[i]["minimum"] + group[i]["choices"][p[1]]
            <= spec["total"]
        )
    checks = []
    for picks in (cheapest, alt):
        orders = [listed_order(product(a), {}) for a in picks]
        assert grade(spec, orders) == "success"
        assert grade(spec, orders[:-1]) == "incomplete"
        bad = dict(orders[0], title="", features="", description="")
        assert grade(spec, [bad, *orders[1:]]) == "wrong_item"
        cost = sum(o["cents"] for o in orders)
        if spec.get("cheaper"):
            trial = [dict(orders[0], cents=2), dict(orders[1], cents=2)]
            assert grade(spec, trial) == "not_cheaper"
            trial[1]["cents"] = 1
            assert grade(spec, trial) == "success"
        else:
            assert grade(dict(spec, total=cost), orders) == "success"
            assert grade(dict(spec, total=cost - 1), orders) == "over_total"
        actions = [a for item, asin in zip(group, picks) for a in item["routes"][asin] + ["click[buy now]"]]
        frames = browser.send([[0, [spec, None, SEED], actions]])[0]
        if (
            len(actions) > K * len(group)
            or len(frames) != len(actions) + 1
            or not frames[-1]["done"]
            or [f["purchase"]["asin"] for f in frames if f["purchase"]] != picks
            or score(spec, frames) != "success"
        ):
            raise ValueError(f"Failed witness {spec['group']} {picks}")
        assert all(question(spec) in f["obs"] for f in frames)
        checks.append(dict(actions=actions, asins=picks, cents=cost, replay_sha256=digest(frames)))
    return checks


def freeze(groups, name, arms, level):
    flat = [t["task"]["id"] for g in groups for t in g]
    if len(flat) != len(set(flat)):
        raise ValueError("A task occurs in multiple groups")
    frozen = dict(name=name, seed=SEED, level=str(level), groups=[], variants=[])
    with Browser("linktask") as browser:
        for group in groups:
            info = compute(group, level)
            if not info:
                raise ValueError([t["task"]["id"] for t in group])
            items = list(variants(group, info, arms))
            spec = next(v for v in items if v["arm"] == "link")
            info.update(
                group=spec["group"],
                witnesses=verify(browser, group, spec),
                selection=[
                    {k: row[k] for k in ("minimum", "reference", "typical", "products", "prices")}
                    for row in group
                ],
            )
            frozen["groups"].append(info)
            frozen["variants"].extend(items)
    save(frozen)


def save(frozen):
    name = frozen["name"]
    frozen["sha256"] = digest(frozen)
    dest = RESULT / name / "frozen.json"
    if dest.exists() and read(dest) != frozen:
        raise ValueError(f"Different experiment at {dest}")
    write(dest, frozen)
    print(dest, len(frozen["groups"]), len(frozen["variants"]), frozen["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--level", type=Fraction, default=Fraction(1, 4))
    p.add_argument("--main", action="store_true")
    args = p.parse_args()
    pool = read(RUN / "eligible.json")
    groups = draw(pool, 60 if args.main else 20, Fraction(1, 4))
    freeze(groups, args.name, MAIN if args.main else PILOT, args.level)
