"""Reconcile native open-loop replays with the exact evaluation episode IDs."""

from __future__ import annotations

import re
from collections import Counter
from itertools import groupby

from tgte.exposure import table
from tgte.io import load


def menu_at(trace, step):
    """Check the original observation at a 1-based first difference and its reply."""
    steps = trace["steps"]
    if not step or trace["task"].get("env") != "sciworld":
        return False, False
    menu = bool(re.search(r"(?m)^\s*[0-9]+:", steps[step - 1]["state"]["obs"]))
    return menu, menu and step < len(steps) and steps[step]["action"].strip().isdigit()


def compact(trace, comparison):
    assert trace["task"]["id"] == comparison["task"]
    assert len(trace["steps"]) == comparison["original_steps"]
    s = comparison["first_difference"]
    menu, numeric = menu_at(trace, s if "obs" in comparison["fields"] else 0)
    return dict(
        task_id=comparison["task"],
        original_steps=comparison["original_steps"],
        replay_steps=comparison["replay_steps"],
        first_difference=s,
        fields="|".join(comparison["fields"]),
        numbered_menu=int(menu),
        numeric_reply=int(numeric),
        reward_changed=comparison["reward_changed"],
        success_changed=comparison["success_changed"],
    )


def totals(rows):
    out = Counter()
    for r in rows:
        first = int(r["first_difference"])
        n, m = int(r["original_steps"]), int(r["replay_steps"])
        menu, number = int(r["numbered_menu"]), int(r["numeric_reply"])
        reward, success = int(r["reward_changed"]), int(r["success_changed"])
        assert 0 < m <= n and 0 <= first <= m
        assert bool(first) == bool(r["fields"])
        assert 0 <= number <= menu <= int("obs" in r["fields"].split("|"))
        assert not number or first < n
        assert reward in (0, 1) and success in (0, 1)
        if not first:
            assert n == m and not reward and not success
        out.update(
            episodes=1,
            original_steps=n,
            replay_steps=m,
            differences=int(first > 0),
            observation_only=int(r["fields"] == "obs"),
            reward_changed=reward,
            success_changed=success,
            numbered_menu=menu,
            numeric_reply=number,
            reward_after_number=reward * number,
            success_after_number=success * number,
        )
    return dict(out)


def key(r):
    return r["model"], r["env"], r["arm"], int(r["seed"]) if r["seed"] else None, r["part"]


def verify_reissues(root):
    ledger = {}
    for row in table(root / "test_episodes.csv.gz"):
        k = (key(row), row["task_id"])
        assert k not in ledger
        ledger[k] = int(row["actions"])
    expected = load(root / "evaluation_replays.json")
    groups = groupby(table(root / "evaluation_replay_episodes.csv.gz"), key)
    by_env = {}
    for (trial, rows), d in zip(groups, expected["details"], strict=True):
        assert trial == key(d)
        items = list(rows)
        for r in items:
            assert ledger.pop((trial, r["task_id"])) == int(r["original_steps"])
        info = totals(items)
        assert all(d[k] == v for k, v in info.items())
        if trial[1] != "sciworld":
            assert not info["differences"]
        by_env.setdefault(trial[1], Counter()).update(info)
    assert not ledger and expected["summary"] == by_env
    return sum(s["episodes"] for s in by_env.values())
