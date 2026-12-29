"""Descriptive family summaries and grouped sensitivity checks from portable data."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.reproduce import check_equal, read_ledger
from tgte.io import load, save
from tgte.metrics import csv_file
from tgte.reissues import compact, totals, verify_reissues
from tgte.splits import ROOT, tasks
from tgte.statistics import cluster_map, grouped_interval, interval
from tgte.study import RUNS, protocol


def family_summary(data, plan, size, env, pop):
    parts = ["test", "extended"] if pop == "full" else ["test"]
    items = [x for p in parts for x in tasks(env, p)]
    strata, clusters = cluster_map(env, items)
    names = np.array([r["family"] for r in items])
    arms = ["base", *plan["arms"]]
    rates = {}
    for arm in arms:
        seeds = [None] if arm == "base" else plan["seeds"]
        rates[arm] = np.array(
            [
                [entry["success"] for part in parts for entry in data[size, env, arm, seed, part]]
                for seed in seeds
            ],
            dtype=float,
        )
    delta = (rates["self"] - rates["baseline"]).mean(0)
    group, draws = grouped_interval(delta, strata, clusters, env + "/" + pop)
    ident = dict(model=size, env=env, population=pop)
    result = []
    for f in sorted(set(names.tolist())):
        mask = names == f
        outcome = dict(**ident, family=f, n=int(mask.sum()))
        for arm in arms:
            outcome[arm] = float(rates[arm][:, mask].mean())
            outcome[arm + "_wins"] = int(rates[arm][:, mask].sum())
        outcome["delta"] = float(delta[mask].mean())
        result.append(outcome)
    return result, dict(**ident, **group), draws


def verify_grouping():
    goals = ROOT / "data/webshop/goals.json"
    if not goals.exists():
        return
    contents = load(goals)
    items = tasks("webshop", "test")
    _, labels = cluster_map("webshop", items)
    product = {contents[int(t["id"])]["asin"] for t in items}
    actual = {contents[int(t["id"])]["asin"]: g for t, g in zip(items, labels, strict=True)}
    assert len(set(labels)) == len(product) == 497
    assert all(actual[contents[int(t["id"])]["asin"]] == g for t, g in zip(items, labels, strict=True))


def describe(out, verify=False):
    plan = protocol()
    ledger = read_ledger(out / "test_episodes.csv.gz", plan)
    verify_grouping()
    all_data = load(out / "summary.json")
    family = []
    groups = []
    boot = []
    for m in plan["models"]:
        for e in plan["envs"]:
            for pop in ["main", "full"] if e == "sciworld" else ["main"]:
                rows, r, draws = family_summary(ledger, plan, m, e, pop)
                check = [
                    d
                    for d in all_data["contrasts"]
                    if (d["model"], d["env"], d["population"], d["first"], d["second"])
                    == (m, e, pop, "self", "baseline")
                ]
                assert len(check) == 1 and abs(r["delta"] - check[0]["delta"]) < 1e-10
                for item in all_data["rates"]:
                    if (item["model"], item["env"], item["population"]) == (m, e, pop):
                        assert item["wins"] == sum(row[item["arm"] + "_wins"] for row in rows)
                family += rows
                groups.append(r)
                if pop == "main":
                    boot.append(draws)
    result = dict(cells=groups, macro=interval(np.mean(boot, axis=0)))
    if verify:
        check_equal(family, load(out / "families.json"))
        check_equal(result, load(out / "clustered.json"))
    else:
        save(out / "families.json", family)
        save(out / "clustered.json", result)
        csv_file(out / "families.csv", family)
    print(len(family), "family records and", len(groups), "sensitivity intervals", flush=True)


def audit_replays(path):
    audit = load(path / "audit.json")
    assert audit["full"]
    details = []
    grouped = {}
    episodes = []
    for row in audit["evaluation"]:
        e, part, m, a, seed = (row[k] for k in ("env", "part", "model", "arm", "seed"))
        f = RUNS / "checks/reissued" / f"{e}-{part}-{m}-{a}-{seed or 0}.json.gz"
        check = load(f)
        source = RUNS / m / e
        if a != "base":
            source = source / a / f"seed-{seed}"
        digest = hashlib.sha256()
        shards = sorted((source / part).glob("*.json.gz"))
        for shard in shards:
            digest.update(shard.read_bytes())
        assert digest.hexdigest() == check["input"]
        assert [x["task"] for x in check["items"]] == [t["id"] for t in tasks(e, part)]
        keys = dict(model=m, env=e, arm=a, seed=seed, part=part)
        assert all(check[k] == v for k, v in keys.items())
        traces = (t for shard in shards for t in load(shard))
        items = [compact(t, x) for t, x in zip(traces, check["items"], strict=True)]
        info = totals(items)
        assert all(info[k] == v for k, v in check["counts"].items())
        assert len(check["items"]) == info["episodes"] == row["episodes"]
        if e != "sciworld":
            assert not info["differences"]
        grouped.setdefault(e, Counter()).update(info)
        details.append(keys | info)
        episodes.extend(keys | item for item in items)
    save(path / "evaluation_replays.json", dict(summary=grouped, details=details))
    csv_file(path / "evaluation_replays.csv", details)
    csv_file(path / "evaluation_replay_episodes.csv.gz", episodes)
    assert verify_reissues(path) == len(episodes)
    print(
        "Reissued", sum(r["episodes"] for r in details), "logged command sequences. No score substitution."
    )


def resources(out):
    data = load(out / "summary.json")
    audit = load(out / "audit.json")
    assert audit["full"]
    rows = []
    for r in audit["evaluation"]:
        m, e, a, seed, part = (r[k] for k in ("model", "env", "arm", "seed", "part"))
        path = RUNS / m / e
        if a != "base":
            path = path / a / f"seed-{seed}"
        stats = load(path / part / "summary.json")
        assert stats["tokens"] == r["tokens"] and stats["episodes"] == r["episodes"]
        rows.append(
            dict(
                model=m,
                env=e,
                arm=a,
                seed=seed,
                part=part,
                episodes=r["episodes"],
                generated=r["tokens"],
                actions=stats["counts"]["new_actions"],
                active_seconds=stats["elapsed"],
                simulator_seconds=stats["env_stats"]["seconds"],
            )
        )
    time = sum(v["active_seconds"] for v in rows)
    costs = dict(
        evaluations=len(rows),
        episodes=sum(v["episodes"] for v in rows),
        evaluation_seconds=time,
        training_seconds=sum(r["elapsed"] for r in data["training"]),
        generated=sum(r["generated"] for r in data["training"]),
        evaluation_generated=sum(v["generated"] for v in rows),
        evaluation_actions=sum(v["actions"] for v in rows),
    )
    if "initial" in data:
        costs.update(
            initial_seconds=sum(r["initial_seconds"] for r in data["initial"]),
            selector_seconds=sum(r["selector_elapsed"] for r in data["initial"]),
            probe_seconds=sum(r["probe_seconds"] for r in data["selection"]),
        )
    csv_file(out / "evaluation_costs.csv", rows)
    save(out / "resources.json", costs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--replays", action="store_true")
    p.add_argument("--verify", action="store_true")
    options = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for diagnostic checks")
    describe(options.results, options.verify)
    if not options.verify:
        for directory in (options.results, options.results / "deferral"):
            if (directory / "summary.json").exists():
                resources(directory)
                if options.replays:
                    audit_replays(directory)
