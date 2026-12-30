"""Reproduce the two candidate funnels and measure overlap from task metadata alone."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from tgte.core import digest, norm, read, write
from tgte.lete_house import unpack_edit
from tgte.tte_house import OUTPUT
from tgte.tte_panel import Panel, floor, group_homes
from tgte.tte_pool import SEED, R, W


def census(env):
    """Retain a digest for every candidate accepted by the simulator and null for failures."""
    if env == "web":
        candidates = sorted(read(R / "web-instructions.json"), key=lambda i: digest([SEED, "tte-web", i]))
        paths = {i: W / "web-menu" / (i + ".json") for i in candidates}
    else:
        candidates = {t["id"] for f in OUTPUT.glob("tasks-*.json") for t in read(f)}
        paths = {i: OUTPUT / (digest(i)[:16] + ".json") for i in sorted(candidates)}
    assert len(paths) == {"web": 526, "alf": 346}[env]
    result = {}
    for i, path in paths.items():
        data = read(path)
        if data:
            assert data["task"]["id"] == i
        result[i] = digest(data) if data else None
    target = R / f"{env}-screen.json"
    if target.exists():
        assert read(target) == result
    write(target, result)


def search_key(t):
    return tuple(sorted(norm(" ".join(t["terms"])).split()))


def compare(env, directory):
    """Compare every record from a separate build, including rejected tasks."""
    screen = read(R / f"{env}-screen.json")
    assert len(screen) == {"web": 526, "alf": 346}[env]
    verified = 0
    for i, expected in screen.items():
        name = i if env == "web" else digest(i)[:16]
        row = read(directory / (name + ".json"))
        if expected is None:
            assert row is None
        else:
            assert row["task"]["id"] == i and digest(row) == expected
            verified += 1
    return dict(
        records=len(screen), verified=verified, rejected=len(screen) - verified, screen=digest(screen)
    )


def separate(panel, baskets):
    """Return test parents with no product also eligible outside the test group."""
    kept = set()
    for test in panel.groups:
        others = set().union(*(baskets[i] for i in panel.ids if i not in test))
        kept.update(i for i in test if not baskets[i].intersection(others))
    return kept


def web_subsets(panel):
    pilot = read("results/lete/split.json")
    new = set(panel.ids) - set(pilot["train"] + pilot["dev"])
    ranks = separate(panel, {i: set(m["ranks"]) for i, m in panel.menus.items()})
    witness = separate(panel, {i: {c["witness"] for c in m["choices"]} for i, m in panel.menus.items()})
    return dict(
        no_pilot=new,
        no_shared_witness=witness,
        no_shared_product=ranks,
        no_pilot_or_shared_product=new & ranks,
    )


def describe(panel):
    env = panel.env
    screen = read(R / f"{env}-screen.json")
    eligible = {i: v for i, v in screen.items() if v}
    shared = dict(
        screened=len(screen),
        verified=len(eligible),
        chosen=len(panel.ids),
        choices=panel.width,
        edits=panel.width * len(panel.ids),
        digest=digest(panel.menus),
    )
    for i, m in panel.menus.items():
        assert digest(m) == eligible[i]
    for key, counts in [
        ("original_actions", [len(m["original_actions"]) for m in panel.menus.values()]),
        ("edit_actions", [len(c["actions"]) for m in panel.menus.values() for c in m["choices"]]),
    ]:
        shared[key] = dict(
            min=min(counts), median=float(np.median(counts)), max=max(counts), total=sum(counts)
        )
    if env == "web":
        source = read(R / "web-instructions.json")
        assert set(source) == set(screen)
        seen = set()
        order = []
        for i in sorted(eligible, key=lambda a: digest([SEED, "tte-web", a])):
            key = search_key(source[i])
            if key not in seen:
                order.append(i)
                seen.add(key)
        assert set(order[:200]) == set(panel.ids)
        assert len({norm(m["task"]["original"]) for m in panel.menus.values()}) == len(panel.ids)
        shared.update(
            distinct_eligible=len(order),
            categories=Counter(m["task"]["category"] for m in panel.menus.values()),
            n_distinct_witnesses=len({c["witness"] for m in panel.menus.values() for c in m["choices"]}),
            n_distinct_products=len({a for m in panel.menus.values() for a in m["ranks"]}),
            subsets={
                k: dict(parents=len(v), by_fold=[len(set(g) & v) for g in panel.groups])
                for k, v in web_subsets(panel).items()
            },
        )
    else:
        assert group_homes(eligible) == panel.groups
        shared.update(
            sources=Counter(m["task"]["split"] for m in panel.menus.values()),
            floors=len(set(map(floor, panel.ids))),
            floors_by_fold=[len(set(map(floor, g))) for g in panel.groups],
            objects=Counter(unpack_edit(i, [])[0] for i in panel.ids),
            destinations=Counter(unpack_edit(i, [])[1] for i in panel.ids),
            replacements=Counter(
                unpack_edit(i, m["choices"][5]["edit"])[1] for i, m in panel.menus.items()
            ),
        )
    return shared


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    p.add_argument("--collect", action="store_true")
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    if args.collect:
        census(args.env)
    if args.compare:
        matched = compare(args.env, args.compare)
        write(R / f"{args.env}-rebuild.json", matched)
        print(matched)
    data = describe(Panel.open(args.env))
    write(R / f"{args.env}-inventory.json", data)
    print(data)
