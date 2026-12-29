"""Fresh model and environment processes for a paired greedy rerun.

This study is a stability diagnostic. It never writes to the original evaluations,
loads their actions into the policy process, updates a policy or selects weights.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import signal
import sys
from pathlib import Path

from scripts import matrix
from scripts.status import progress
from tgte.identity import file_hash
from tgte.io import load
from tgte.study import ROOT, RUNS, Job, jobs, protocol

DEST = RUNS / "repeat"
OUT = ROOT / "results/stability"
SCOPES = ["science", "main", "full"]


def rule():
    checksum, name = (ROOT / "configs/repeat.sha256").read_text().split()
    if checksum != file_hash(ROOT / name):
        raise RuntimeError("Repeat evaluation rules changed")
    result = load(ROOT / name)
    plan = protocol()
    assert result["seeds"] == plan["seeds"] and result["policies"] == ["base", *plan["arms"]]
    return result


def entries(scope):
    plan = protocol()
    settings = rule()
    for env, part in settings["scopes"][scope]:
        for size in plan["models"]:
            for arm in settings["policies"]:
                for seed in [None] if arm == "base" else settings["seeds"]:
                    yield size, env, arm, seed, part


def location(size, env, arm, seed, part):
    folder = Path(size) / env
    if arm != "base":
        folder = folder / arm / f"seed-{seed}"
    return folder / part


def repeat_jobs(scope):
    result = []
    main = jobs(protocol())
    source = {job.output: job for job in main if job.stage in ("test", "extended")}
    for trial in entries(scope):
        size, env, arm, seed, part = trial
        directory = location(*trial)
        first = source[RUNS / directory / "summary.json"]
        command = (*first.command, "--out", str(DEST / directory))
        output = DEST / directory / "summary.json"
        requires = [first.output, *first.requires]
        if part == "extended":
            requires.append(DEST / directory.parent / "test/summary.json")
        # Dispatch whole main tasks before assigning very long extended batches.
        prio = (int(part == "extended"), ["sciworld", "webshop", "alfworld"].index(env), int(size == "4b"))
        result.append(Job("repeat-" + first.name, part, tuple(requires), output, command, prio))
    return sorted(result, key=lambda x: x.priority)


def run(args):
    queue = repeat_jobs(args.scope)
    if args.action == "status":
        print(json.dumps(progress(queue)))
        return 0
    if args.action == "plan":
        print(len(queue), "jobs", sum(job.done() for job in queue), "finished")
        if args.commands:
            import shlex

            for job in queue:
                print(job.name, shlex.join(job.command))
        return 0
    if not all(j.done() for j in jobs(protocol())):
        raise RuntimeError("Finish the primary study before repeating its evaluations")
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        raise ValueError("Choose distinct nonnegative GPU indexes")

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    matrix.LOGS.mkdir(parents=True, exist_ok=True)
    with (RUNS / ".matrix.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return matrix.run(queue, args.gpus, args.ongoing, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["plan", "run", "status"])
    p.add_argument("--scope", choices=SCOPES, required=True)
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--ongoing", nargs="*", default=[])
    p.add_argument("--commands", action="store_true")
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    sys.exit(run(p.parse_args()))
