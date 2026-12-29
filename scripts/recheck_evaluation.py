"""Reissue logged actions for a simulator stability check, without the policy.

Run on the relevant native Python. These are diagnostic, open-loop replays.
Never substitute their outcomes for model decisions or native evaluation scores.
"""

import argparse
import hashlib
import time
from collections import Counter
from multiprocessing import Pool

from scripts import replay_check
from tgte.io import load, save
from tgte.splits import ROOT, tasks


def reissue(t):
    env = replay_check.GAME
    state = env.reset(t["task"])
    assert t["start"] == 0
    if state != t["initial"]:
        raise RuntimeError("Initial state changed for " + t["task"]["id"])
    first, fields, count = 0, [], 0
    for i, current in enumerate(t["steps"], 1):
        if state["done"]:
            break
        state = env.step(current["action"])
        count += 1
        if not first and state != current["state"]:
            first, fields = i, [k for k in state if state[k] != current["state"][k]]
    original = t["steps"][-1]["state"]
    assert count == len(t["steps"]) or first
    return dict(
        task=t["task"]["id"],
        original_steps=len(t["steps"]),
        replay_steps=count,
        first_difference=first,
        fields=fields,
        reward_changed=int(state["reward"] != original["reward"]),
        success_changed=int(state["success"] != original["success"]),
    )


def inspect(pool, size, env, arm, seed, part):
    folder = ROOT / "runs" / size / env
    if arm != "base":
        folder = folder / arm / f"seed-{seed}"
    path = folder / part
    if not (path / "summary.json").is_file():
        return None
    label = f"{env}-{part}-{size}-{arm}-{seed or 0}"
    target = ROOT / "runs/checks/reissued" / (label + ".json.gz")
    inputs = sorted(path.glob("*.json.gz"))
    digest = hashlib.sha256()
    for f in inputs:
        digest.update(f.read_bytes())
    if target.exists() and load(target).get("input") == digest.hexdigest():
        return load(target)["counts"]
    rows = [tr for f in inputs for tr in load(f)]
    assert [t["task"] for t in rows] == tasks(env, part)
    items = list(pool.imap(reissue, rows, chunksize=4))
    totals = Counter(
        episodes=len(items),
        original_steps=sum(r["original_steps"] for r in items),
        replay_steps=sum(r["replay_steps"] for r in items),
        differences=sum(bool(r["first_difference"]) for r in items),
        observation_only=sum(r["fields"] == ["obs"] for r in items),
        reward_changed=sum(r["reward_changed"] for r in items),
        success_changed=sum(r["success_changed"] for r in items),
    )
    save(
        target,
        dict(
            input=digest.hexdigest(),
            env=env,
            model=size,
            arm=arm,
            seed=seed,
            part=part,
            counts=totals,
            items=items,
        ),
    )
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("env", choices=["alfworld", "sciworld", "webshop"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--base", action="store_true")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--available", action="store_true")
    args = parser.parse_args()
    plan = load(ROOT / "configs/study.json")
    start = time.monotonic()
    checks = Counter()
    variants = [("base", None)]
    if not args.base:
        arms = plan["arms"] + (["deferred"] if args.control else [])
        variants.extend((a, s) for a in arms for s in plan["seeds"])
    n = 0
    with Pool(args.workers, initializer=replay_check.init, initargs=(args.env,)) as pool:
        for part in ["test", "extended"] if args.env == "sciworld" else ["test"]:
            for size in plan["models"]:
                for arm, seed in variants:
                    result = inspect(pool, size, args.env, arm, seed, part)
                    if result is None:
                        if not args.available and not (args.base and part == "extended"):
                            raise RuntimeError(
                                f"No completed evaluation for {size} {args.env} {arm} {seed} {part}"
                            )
                        continue
                    n += 1
                    checks.update(result)
                    print(
                        args.env,
                        n,
                        checks["episodes"],
                        "episodes",
                        checks["replay_steps"],
                        "actions",
                        checks["differences"],
                        "disagreements",
                        round(time.monotonic() - start, 1),
                        "s",
                        flush=True,
                    )
    print("Cumulative simulator check", dict(checks), flush=True)
    if args.env != "sciworld" and checks["differences"]:
        raise RuntimeError("Unexpected deterministic simulator difference")


if __name__ == "__main__":
    main()
