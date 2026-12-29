"""Read-only, foreground monitor for an existing local experiment.

No inference, job management or score reporting. Linux process descriptors allow
an immediate return on a worker or controller exit even if its log is silent.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import select
import time

from scripts.matrix import LOGS, process_alive
from scripts.status import active, progress
from tgte.study import jobs, protocol


def participants(ctrl, workers):
    if ctrl:
        yield ctrl, "controller"
    for gpu, r in sorted(workers.items()):
        yield r["pid"], f"GPU {gpu} {r['job']}"


def oldest(workers, now):
    stamps = []
    for gpu, r in workers.items():
        log = LOGS / (r["job"] + ".log")
        t0 = dt.datetime.fromisoformat(r["at"]).timestamp()
        if log.exists():
            t0 = max(t0, log.stat().st_mtime)
        stamps.append((now - t0, gpu, r["job"]))
    return max(stamps, default=(0.0, None, None))


def observe(ctrl, seconds, stale):
    workers = active()
    if not workers:
        return "no active jobs"
    identities = {}
    poller = select.poll()
    deadline = time.monotonic() + seconds
    try:
        for pid, who in participants(ctrl, workers):
            if not process_alive(pid):
                return f"exited: {who} pid={pid}"
            if not hasattr(os, "pidfd_open"):
                continue
            try:
                fd = os.pidfd_open(pid)
            except ProcessLookupError:
                return f"exited: {who} pid={pid}"
            except OSError:
                # Some custom kernels or container profiles lack pidfd.
                continue
            identities[fd] = who, pid
            poller.register(fd, select.POLLIN)
        while True:
            for pid, who in participants(ctrl, workers):
                if not process_alive(pid):
                    return f"exited: {who} pid={pid}"
            if active() != workers:
                return "worker change"
            age, gpu, job = oldest(workers, time.time())
            if age >= stale:
                return f"check log: GPU {gpu} {job} unchanged for {age:.0f} seconds"
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "status"
            interval = 15 if identities and len(identities) == len(workers) + bool(ctrl) else 5
            events = poller.poll(max(1, int(1000 * min(remaining, interval, stale - age))))
            if events:
                who, pid = identities[events[0][0]]
                return f"exited: {who} pid={pid}"
    finally:
        for fd in identities:
            os.close(fd)


def display(plan):
    state = progress(plan)
    print(" ".join(f"{k}={a}/{b}" for k, (a, b) in state["stages"].items() if b))
    print(
        f"GRPO {state['generated']:,}/{state['budget']:,} tokens ({state['percent']:.2f}%), {state['updates']} updates"
    )
    for gpu, rec in state["workers"].items():
        print(f"GPU {gpu}", *(f"{k}={v}" for k, v in rec.items()))
    if (LOGS / "workflow.jsonl").exists():
        for r in (LOGS / "workflow.jsonl").read_text().splitlines()[-2:]:
            print(r[:320])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pid", type=int, help="Local PID of the current experiment controller")
    p.add_argument("--wait", type=float, default=0, help="Wait for a worker event for up to N seconds")
    p.add_argument("--stale", type=float, default=300, help="Alert after N seconds of log silence")
    p.add_argument(
        "--control", type=int, choices=[1, 2, 3], help="Show the supplementary study, with N seeds"
    )
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    if args.wait < 0 or args.stale <= 0:
        p.error("Use a nonnegative wait and strictly positive silence threshold")
    report = observe(args.pid, args.wait, args.stale)
    print(dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), report)
    if args.control:
        from scripts.deferral import control_jobs, study

        display(control_jobs(study(args.control), args.extended))
    else:
        display(jobs(protocol()))
