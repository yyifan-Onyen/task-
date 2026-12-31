"""Reconcile solver logs against locked menus, then release compact eight-bit response panels."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from scripts.tte_models import MODELS
from tgte.browser import Browser
from tgte.core import K, N, digest, passes, read, write
from tgte.lgte_pool import purchase
from tgte.solve import action
from tgte.transfer import LIMIT
from tgte.tte_evidence import offline_purchase
from tgte.tte_pool import R, W, load_gzip
from tgte.tte_run import SETTINGS, blocks, selection_hash

STAGES = ("base", "table", "rebase", "retest")


def check_block(path, jobs, key, env, alias, stage, portable=False):
    block = load_gzip(path)
    assert block["key"] == key and block["model"] == list(MODELS[alias])
    assert (block["policy"], block["env"], block["stage"]) == (alias, env, stage)
    assert block["settings"] == SETTINGS and block["seconds"] > 0
    if stage in ("rebase", "retest"):
        assert block["selection_hash"] == selection_hash(env)
    limit = K if env == "web" else LIMIT
    cost = Counter(episodes=len(jobs), seconds=block["seconds"])
    points, seeds = {}, []
    for r, job in zip(block["rows"], jobs, strict=True):
        assert all(r[k] == v for k, v in job.items())
        states = r["frames"]
        steps = r["steps"]
        last = states[-1]
        assert len(states) == len(steps) + 1 and 1 <= len(steps) <= limit
        assert last["done"] or len(steps) == limit
        assert not any(s["done"] for s in states[:-1])
        assert r["instruction"] in states[0]["obs"]
        if env == "web":
            order = offline_purchase(r["task"]["id"], last) if portable else purchase(last)
            ok = passes(r["task"], order, r["edit"])
        else:
            ok = last["won"]
        assert ok == r["ok"]
        cost.update({"wins": int(ok), "timeouts": int(not last["done"]), "actions": len(steps)})
        seeds.append(r["seed"])
        for j, s in enumerate(steps):
            assert s["action"] == action(s["raw"])
            assert s["seed"] == int(digest([r["seed"], j])[:15], 16)
            for field in ("input_tokens", "output_tokens", "truncated"):
                cost[field] += s[field]
            cost["truncated_turns"] += int(s["truncated"] > 0)
        rsp = points.setdefault((r["task"]["id"], r["j"]), [])
        assert r["repeat"] == len(rsp)
        rsp.append(int(ok))
    assert all(len(v) == N for v in points.values())
    return points, seeds, cost, block["gpu"]


def check_policy(job):
    env, alias, stage, portable = job
    costs = Counter()
    devices = Counter()
    hashes = {}
    seeds, masks = [], {}
    for path, jobs, key in blocks(env, alias, stage):
        rows, keys, cost, gpu = check_block(path, jobs, key, env, alias, stage, portable)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        costs.update(cost)
        devices[gpu] += len(jobs)
        seeds.extend(keys)
        for (i, j), rsp in rows.items():
            a = masks.setdefault(i, [])
            assert (j == -1 and not a) or j == len(a)
            a.append(sum(v << k for k, v in enumerate(rsp)))
    print(alias, stage, costs["wins"], costs["episodes"], flush=True)
    return alias, dict(masks=masks, cost=costs, devices=devices, files=hashes), seeds


def collect(env, stage, workers, portable=False):
    tasks = [(env, alias, stage, portable) for alias in MODELS]
    values, seeds = {}, []
    with ProcessPoolExecutor(workers) as pool:
        for alias, data, keys in pool.map(check_policy, tasks):
            values[alias] = data
            seeds.extend(keys)
    assert len(set(seeds)) == len(seeds)
    path = R / f"{env}-{stage}.json"
    out = dict(
        menus=digest(load_gzip(R / f"{env}-menus.json.gz")),
        policies=values,
        models=MODELS,
        seed_sha256=digest(seeds),
        settings=SETTINGS,
    )
    if stage in ("rebase", "retest"):
        out["selection_hash"] = selection_hash(env)
    if path.exists():
        assert digest(read(path)) == digest(out)
    write(path, out)


def check_trajectory(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"{path} does not match the recorded trajectory")


def replay_counts(audit, sha):
    result = read(audit)
    if result.pop("sha256", None) != sha:
        raise ValueError(f"{audit} belongs to a different trajectory")
    if set(result) != {"episodes", "actions"} or not all(type(v) is int and v > 0 for v in result.values()):
        raise ValueError(f"Invalid native replay counts in {audit}")
    return result


def native_replay(args):
    env, todo = args
    with Browser("webshop" if env == "web" else "lete-alf") as browser:
        for path, audit, sha in todo:
            check_trajectory(path, sha)
            if audit.exists():
                replay_counts(audit, sha)
                continue
            rows = load_gzip(path)["rows"]
            cmds = [
                [
                    i if env == "web" else 0,
                    [r["task"], r["edit"], r["seed"]],
                    [s["action"] for s in r["steps"]],
                ]
                for i, r in enumerate(rows)
            ]
            poses = browser.send(cmds)
            for r, states in zip(rows, poses, strict=True):
                assert r["frames"] == states, (path, r["seed"])
            write(audit, dict(sha256=sha, episodes=len(rows), actions=sum(len(c[-1]) for c in cmds)))
            print(path, len(rows), flush=True)


def replay(env, stage, workers, every, ready=False):
    if every < 1 or workers < 1:
        raise ValueError("Both worker count and replay stride must be positive")
    tasks = []
    if ready:
        # Only consume complete blocks. Partial runs never publish a final audit.
        inventory = {
            alias: dict(
                files={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (W / env / stage / alias).glob("*.json.gz")
                }
            )
            for alias in MODELS
        }
    else:
        inventory = read(R / f"{env}-{stage}.json")["policies"]
    for alias, data in inventory.items():
        values = sorted(data["files"].items(), key=lambda item: digest([env, stage, alias, item[0]]))
        for file, sha in values[::every]:
            path = W / env / stage / alias / file
            audit = W / "audit" / env / stage / alias / file.replace(".gz", "")
            tasks.append((path, audit, sha))
    outstanding = []
    summary = Counter()
    for path, audit, sha in tasks:
        if not audit.exists():
            outstanding.append((path, audit, sha))
            continue
        # A previous pass certifies only the original bytes. Even when all markers
        # exist we must reject a deleted, replaced or truncated trajectory.
        check_trajectory(path, sha)
        summary.update(replay_counts(audit, sha))
    if outstanding:
        with ProcessPoolExecutor(workers) as pool:
            list(
                pool.map(
                    native_replay,
                    [(env, outstanding[j::workers]) for j in range(min(workers, len(outstanding)))],
                )
            )
    for _, audit, sha in outstanding:
        summary.update(replay_counts(audit, sha))
    if ready:
        print("Completed blocks", len(tasks), summary, flush=True)
        return
    report = R / f"{env}-{stage}-replay.json"
    if every == 1:
        for key in ("episodes", "actions"):
            assert summary[key] == sum(s["cost"][key] for s in inventory.values())
    else:
        report = W / "audit" / f"{env}-{stage}-every-{every}.json"
    write(
        report,
        dict(
            totals=summary,
            every=every,
            blocks=len(tasks),
            files=[str(path.relative_to(W)) for path, _, _ in tasks],
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain active.")
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--portable", action="store_true", help="Use the compact WebShop scoring evidence")
    p.add_argument("--replay", type=int, metavar="EVERY")
    p.add_argument(
        "--ready", action="store_true", help="Replay available blocks without publishing a total"
    )
    a = p.parse_args()
    if a.workers < 1 or (a.replay is not None and a.replay < 1):
        p.error("Both worker count and replay stride must be positive")
    if a.replay is not None or a.ready:
        replay(a.env, a.stage, a.workers, a.replay or 1, a.ready)
    else:
        collect(a.env, a.stage, a.workers, a.portable)
