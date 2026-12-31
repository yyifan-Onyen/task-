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


def native_replay(args):
    env, todo = args
    with Browser("webshop" if env == "web" else "lete-alf") as browser:
        for path, audit, sha in todo:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
            if audit.exists():
                assert read(audit)["sha256"] == sha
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
    outstanding = [t for t in tasks if not t[1].exists()]
    if outstanding:
        with ProcessPoolExecutor(workers) as pool:
            list(
                pool.map(
                    native_replay,
                    [(env, outstanding[j::workers]) for j in range(min(workers, len(outstanding)))],
                )
            )
    summary = Counter()
    for _, audit, sha in tasks:
        result = read(audit)
        assert result.pop("sha256") == sha
        summary.update(result)
    if ready:
        print("Completed blocks", len(tasks), summary, flush=True)
        return
    if every == 1:
        for key in ("episodes", "actions"):
            assert summary[key] == sum(s["cost"][key] for s in inventory.values())
    write(
        R / f"{env}-{stage}-replay.json",
        dict(
            totals=summary,
            every=every,
            blocks=len(tasks),
            files=[str(path.relative_to(W)) for path, _, _ in tasks],
        ),
    )


if __name__ == "__main__":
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
    if a.replay or a.ready:
        replay(a.env, a.stage, a.workers, a.replay or 1, a.ready)
    else:
        collect(a.env, a.stage, a.workers, a.portable)
