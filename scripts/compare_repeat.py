"""Audit closed-loop greedy repeats and compare outcomes without pooling the runs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from statistics import mean

from scripts.repeat import DEST, OUT, SCOPES, entries, location, repeat_jobs, rule
from scripts.reproduce import check_equal, read_ledger
from tgte.exposure import table
from tgte.io import load, save
from tgte.metrics import csv_file
from tgte.reissues import menu_at
from tgte.rollout import finished, reward, success, tokens
from tgte.study import ROOT, RUNS, protocol


def discrepancy(a, b):
    """What first differed, respecting the action-then-feedback ordering?"""
    assert a["task"] == b["task"] and a["initial"] == b["initial"]
    assert a["start"] == b["start"] == 0 and finished(a) and finished(b)
    cause = "identical"
    at = 0
    for i, (s, r) in enumerate(zip(a["steps"], b["steps"]), 1):
        if s == r:
            continue
        if s["action"] != r["action"]:
            cause = "action"
        elif s["ids"] != r["ids"]:
            cause = "tokens"
        elif s["state"]["obs"] != r["state"]["obs"]:
            cause = "observation"
        else:
            assert s["state"] != r["state"]
            cause = "other_state"
        at = i
        break
    if not at:
        assert a == b

    def different(key):
        return [s[key] for s in a["steps"]] != [s[key] for s in b["steps"]]

    menu, number = menu_at(a, at if cause == "observation" else 0)
    return dict(
        task_id=a["task"]["id"],
        first_step=at,
        first_difference=cause,
        numbered_menu=int(menu),
        numeric_reply=int(number),
        observations_changed=int(
            [s["state"]["obs"] for s in a["steps"]] != [s["state"]["obs"] for s in b["steps"]]
        ),
        ids_changed=int(different("ids")),
        actions_changed=int(different("action")),
        original_success=int(success(a)),
        repeat_success=int(success(b)),
        success_changed=int(success(a) != success(b)),
        original_reward=reward(a),
        repeat_reward=reward(b),
        reward_changed=int(reward(a) != reward(b)),
        repeat_actions=len(b["steps"]),
        repeat_tokens=tokens(b),
    )


def traces(directory):
    for f in sorted(directory.glob("*.json.gz")):
        yield from load(f)


def audit(scope, root, out):
    from tgte.audit import audit_test

    plan = protocol()
    executed = list(entries(scope))
    assert all(j.done() for j in repeat_jobs(scope))
    original = load(root / "audit.json")
    assert original["full"]
    initial = {(r["model"], r["env"], r["arm"], r["seed"], r["part"]): r for r in original["evaluation"]}
    checks = []

    def episodes():
        for trial in executed:
            m, e, arm, seed, part = trial
            path = location(*trial)
            check = audit_test(plan, m, e, arm, seed, part=part, eval_root=DEST)
            for k in ("episodes", "initial_states", "policy"):
                assert check[k] == initial[trial][k]
            meta = load(DEST / path / "summary.json")
            assert meta["identity"] == load(RUNS / path / "manifest.json")
            checks.append(dict(**check, elapsed=meta["elapsed"]))
            for a, b in zip(traces(RUNS / path), traces(DEST / path), strict=True):
                yield dict(model=m, env=e, arm=arm, seed=seed, part=part, **discrepancy(a, b))
            print("Checked", *trial, flush=True)

    csv_file(out / "episodes.csv.gz", episodes())
    assert len(checks) == len(executed)
    save(out / "audit.json", dict(full=True, scope=scope, checks=checks))


def aggregate(rows):
    counts = Counter(r["first_difference"] for r in rows)
    return dict(
        episodes=len(rows),
        identical=counts["identical"],
        observation_first=counts["observation"],
        numbered_menu=sum(int(r["numbered_menu"]) for r in rows),
        numeric_reply=sum(int(r["numeric_reply"]) for r in rows),
        action_changes_after_menu=sum(int(r["numbered_menu"]) * int(r["actions_changed"]) for r in rows),
        success_changes_after_menu=sum(int(r["numbered_menu"]) * int(r["success_changed"]) for r in rows),
        other_state_first=counts["other_state"],
        action_first=counts["action"],
        token_first=counts["tokens"],
        actions_changed=sum(int(r["actions_changed"]) for r in rows),
        observations_changed=sum(int(r["observations_changed"]) for r in rows),
        ids_changed=sum(int(r["ids_changed"]) for r in rows),
        reward_changed=sum(float(r["original_reward"]) != float(r["repeat_reward"]) for r in rows),
        success_changed=sum(r["original_success"] != r["repeat_success"] for r in rows),
        gained=sum(int(r["original_success"]) < int(r["repeat_success"]) for r in rows),
        lost=sum(int(r["original_success"]) > int(r["repeat_success"]) for r in rows),
        new_actions=sum(int(r["repeat_actions"]) for r in rows),
        generated=sum(int(r["repeat_tokens"]) for r in rows),
    )


def estimate(ledger, m, env, parts, seeds):
    def contrast(field):
        def rate(arm):
            return mean(
                int(r[field]) for s in seeds for part in parts for r in ledger[m, env, arm, s, part]
            )

        left, right = rate("self"), rate("baseline")
        return {"self": left, "baseline": right, "delta": left - right}

    origin = contrast("original_success")
    repeat = contrast("repeat_success")
    return dict(
        model=m,
        env=env,
        population="full" if len(parts) == 2 else "main",
        original_self=origin["self"],
        original_baseline=origin["baseline"],
        original_delta=origin["delta"],
        repeat_self=repeat["self"],
        repeat_baseline=repeat["baseline"],
        repeat_delta=repeat["delta"],
        change=repeat["delta"] - origin["delta"],
    )


def main_effect(effects, plan):
    """Compare the two passes on exactly the original six equally weighted cells."""
    cells = [r for r in effects if r["population"] == "main"]
    keys = {(r["model"], r["env"]) for r in cells}
    assert len(keys) == len(cells)
    if keys != {(m, e) for m in plan["models"] for e in plan["envs"]}:
        return None
    fields = (
        "original_self",
        "original_baseline",
        "original_delta",
        "repeat_self",
        "repeat_baseline",
        "repeat_delta",
        "change",
    )
    return {k: mean(r[k] for r in cells) for k in fields}


def analyze(root, out):
    plan = protocol()
    checks = load(out / "audit.json")
    assert checks["full"]
    scope = checks["scope"]
    original = read_ledger(root / "test_episodes.csv.gz", plan)
    combined = load(root / "summary.json")
    primary = {
        (r["model"], r["env"], r["population"]): r["delta"]
        for r in combined["contrasts"]
        if (r["first"], r["second"]) == ("self", "baseline")
    }
    matched = defaultdict(list)
    by_part = defaultdict(list)
    rows = []
    for r in table(out / "episodes.csv.gz"):
        seed = int(r["seed"]) if r["seed"] else None
        trial = r["model"], r["env"], r["arm"], seed, r["part"]
        ref = original[trial][len(matched[trial])]
        assert ref["task_id"] == r["task_id"] and ref["success"] == int(r["original_success"])
        assert ref["reward"] == float(r["original_reward"])
        assert int(r["reward_changed"]) == int(ref["reward"] != float(r["repeat_reward"]))
        assert int(r["success_changed"]) == int(ref["success"] != int(r["repeat_success"]))
        assert 0 < int(r["repeat_actions"]) <= int(r["repeat_tokens"])
        assert -1 <= float(r["repeat_reward"]) <= 1 and int(r["repeat_success"]) in {0, 1}
        assert r["first_difference"] in {"identical", "action", "observation", "tokens", "other_state"}
        assert (r["first_difference"] == "identical") == (int(r["first_step"]) == 0)
        assert (
            0
            <= int(r["numeric_reply"])
            <= int(r["numbered_menu"])
            <= int(r["env"] == "sciworld" and r["first_difference"] == "observation")
        )
        if r["first_difference"] == "identical":
            assert not any(int(r[k]) for k in ("actions_changed", "observations_changed", "ids_changed"))
            assert r["original_success"] == r["repeat_success"]
            assert r["original_reward"] == r["repeat_reward"]
            assert ref["tokens"] == int(r["repeat_tokens"]) and ref["actions"] == int(r["repeat_actions"])
        matched[trial].append(r)
        by_part[r["env"], r["part"]].append(r)
        rows.append(r)
    assert set(matched) == set(entries(scope)) and len(checks["checks"]) == len(matched)
    for check, key in zip(checks["checks"], entries(scope), strict=True):
        assert tuple(check[k] for k in ("model", "env", "arm", "seed", "part")) == key
        assert check["episodes"] == len(matched[key]) == len(original[key])
        assert check["tokens"] == sum(int(r["repeat_tokens"]) for r in matched[key])
    effects = []
    for m in plan["models"]:
        for e, part in rule()["scopes"][scope]:
            pops = ["test"] if part == "test" else ["test", "extended"]
            eff = estimate(matched, m, e, pops, plan["seeds"])
            assert abs(eff["original_delta"] - primary[m, e, eff["population"]]) < 1e-12
            effects.append(eff)
    overall = main_effect(effects, plan)
    if overall is not None:
        (principal,) = [v for v in combined["macro"] if v["first"] == "self" and v["second"] == "baseline"]
        for field, column in (
            ("original_self", "left"),
            ("original_baseline", "right"),
            ("original_delta", "delta"),
        ):
            assert abs(overall[field] - principal[column]) < 1e-12
    return dict(
        scope=scope,
        evaluations=len(matched),
        elapsed=sum(c["elapsed"] for c in checks["checks"]),
        totals=aggregate(rows),
        partitions=[dict(env=e, part=p, **aggregate(r)) for (e, p), r in by_part.items()],
        effects=effects,
        main_macro=overall,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=SCOPES)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    root = ROOT / "results"
    if not args.verify:
        if not args.scope:
            p.error("Select the executed scope")
        audit(args.scope, root, OUT)
    data = analyze(root, OUT)
    if args.verify:
        check_equal(data, load(OUT / "summary.json"), "repeat")
    else:
        csv_file(OUT / "effects.csv", data["effects"])
        csv_file(OUT / "partitions.csv", data["partitions"])
        save(OUT / "summary.json", data)
    print("Closed-loop repeatability", data["scope"], data["totals"])
