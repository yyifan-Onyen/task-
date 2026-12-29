"""Foreground, resumable execution of independent experiments across local GPUs."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from tgte.splits import ROOT
from tgte.study import RUNS, STAGES, jobs, protocol

LOGS = RUNS / "logs/jobs"


def event(action, **info):
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    record = dict(at=stamp, action=action, **info)
    print(stamp, action, *(f"{k}={v}" for k, v in info.items()), flush=True)
    with (LOGS / "workflow.jsonl").open("a") as log:
        log.write(json.dumps(record) + "\n")


def dispatch(job, gpu, attempt):
    path = LOGS / (job.name + ".log")
    with path.open("a") as log:
        print(
            "\n",
            dt.datetime.now(dt.timezone.utc).isoformat(),
            shlex.join(job.command),
            file=log,
            flush=True,
        )
        child = subprocess.Popen(
            job.command,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
            start_new_session=True,
        )
    event("launched", gpu=gpu, job=job.name, pid=child.pid, attempt=attempt)
    return child


def process_alive(pid):
    """PID 1 in a container can briefly retain an exited worker as a zombie."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state not in {"Z", "X"}


def run(plan, gpus, existing, retries):
    pending = {j.name: j for j in plan if not j.done()}
    active = {}
    failures = Counter()
    blocked = {}
    inherited = {}
    reserved = set()
    for arg in existing:
        device, pid, names = arg.split(":")
        gpu = int(device)
        if gpu not in gpus or gpu in inherited:
            raise ValueError(f"Bad reserved device {arg}")
        keys = names.split(",")
        if set(keys) - {x.name for x in plan} or reserved.intersection(keys):
            raise ValueError(f"Unknown or repeated job in {arg}")
        inherited[gpu] = (int(pid), keys)
        reserved.update(keys)
    event("begin", planned=len(plan), pending=len(pending), gpus=gpus, adopted=len(reserved))
    for gpu, (pid, names) in inherited.items():
        if len(names) == 1:
            event("inherited", gpu=gpu, pid=pid, job=names[0])
    try:
        while pending or active or inherited:
            for gpu, (pid, names) in list(inherited.items()):
                for key in names:
                    if key in pending and pending[key].done():
                        del pending[key]
                        event("adopted_output", gpu=gpu, job=key)
                if not process_alive(pid):
                    del inherited[gpu]
                    reserved.difference_update(names)
                    event("available", gpu=gpu, missing=[k for k in names if k in pending])
            for gpu, (job, child) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                del active[gpu]
                if code == 0 and job.done():
                    event("finished", gpu=gpu, job=job.name, pending=len(pending))
                else:
                    failures[job.name] += 1
                    event("error", gpu=gpu, job=job.name, code=code, attempt=failures[job.name])
                    if failures[job.name] > retries:
                        blocked[job.name] = code
                    else:
                        pending[job.name] = job
            free = [g for g in gpus if g not in active and g not in inherited]
            if free:
                available = sorted(
                    (j for k, j in pending.items() if k not in reserved and j.ready()),
                    key=lambda j: j.priority,
                )
                for gpu, job in zip(free, available):
                    if job.done():
                        del pending[job.name]
                        continue
                    child = dispatch(job, gpu, failures[job.name] + 1)
                    active[gpu] = (job, child)
                    del pending[job.name]
            if not active and not inherited and pending:
                if not any(j.ready() for j in pending.values()):
                    event("missing_inputs", jobs=list(pending)[:12])
                    break
            if active or inherited:
                time.sleep(3)
    finally:
        for _, (job, child) in active.items():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                event("interrupted", job=job.name)
        for _, child in active.values():
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    unfinished = [j.name for j in plan if not j.done()]
    event("end", completed=len(plan) - len(unfinished), failed=blocked, unfinished=unfinished)
    return int(bool(unfinished or blocked))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument(
        "--ongoing",
        nargs="*",
        default=[],
        metavar="GPU:PID:JOB1,JOB2",
        help="Adopt existing preparation processes and reuse each GPU when released",
    )
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--commands", action="store_true")
    opts = parser.parse_args()
    if len(set(opts.gpus)) != len(opts.gpus) or min(opts.gpus) < 0 or opts.retries < 0:
        parser.error("Choose distinct, nonnegative GPU indexes and a nonnegative retry count")
    plan = [j for j in jobs(protocol()) if j.stage in opts.stages]
    print("By stage", Counter(j.stage for j in plan))
    print("Already finished", Counter(j.stage for j in plan if j.done()))
    if opts.commands:
        for job in plan:
            print(job.name, shlex.join(job.command))
    if opts.dry_run:
        return 0
    if not __debug__:
        raise RuntimeError("Runtime assertions must be enabled")
    LOGS.mkdir(exist_ok=True, parents=True)

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with (RUNS / ".matrix.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(plan, opts.gpus, opts.ongoing, opts.retries)


if __name__ == "__main__":
    sys.exit(main())
