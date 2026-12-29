"""Read local controller events. Assignment time includes simulator and process wait."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.deferral import control_jobs, study
from scripts.repeat import repeat_jobs
from scripts.verify_tables import same
from tgte.exposure import table
from tgte.io import load, save
from tgte.metrics import csv_file
from tgte.study import RUNS, jobs, protocol


def graph(root, available):
    planned = {"main": [x for x in jobs(protocol()) if x.stage in ("train", "test", "extended")]}
    if (root / "deferral/summary.json").is_file():
        cfg = load(root / "deferral/summary.json")
        planned["deferral"] = control_jobs(study(len(cfg["seeds"])), cfg["extended"])
    elif available:
        planned["deferral"] = control_jobs(study(3), True)
    if (root / "stability/summary.json").is_file():
        planned["repeat"] = repeat_jobs(load(root / "stability/summary.json")["scope"])
    elif available:
        planned["repeat"] = repeat_jobs("full")
    return {j.name: (part, j) for part, queue in planned.items() for j in queue}


def timestamps(events, plan):
    observed = {}
    finished = set()
    for e in events:
        job = e.get("job")
        if job not in plan:
            continue
        if e["action"] == "launched":
            assert job not in observed and job not in finished
            observed[job] = e
        if e["action"] not in ("finished", "adopted_output", "error", "interrupted") or job not in observed:
            continue
        start = observed.pop(job)
        assert e["gpu"] == start["gpu"]
        tag = "ok" if e["action"] in ("finished", "adopted_output") else e["action"]
        if tag == "ok":
            finished.add(job)
        key, spec = plan[job]
        length = dt.datetime.fromisoformat(e["at"]) - dt.datetime.fromisoformat(start["at"])
        assert length.total_seconds() >= 0
        amount = 0
        if spec.stage == "train" and tag == "ok":
            amount = int(spec.command[spec.command.index("--budget") + 1])
        yield dict(
            study=key,
            job=job,
            stage=spec.stage,
            gpu=start["gpu"],
            attempt=start["attempt"],
            launched=start["at"],
            finished=e["at"],
            seconds=int(length.total_seconds()),
            outcome=tag,
            committed_train_tokens=amount,
        )


def summarize(rows, plan, available):
    by_gpu = defaultdict(Counter)
    scopes = defaultdict(Counter)
    span = defaultdict(list)
    status = set()
    last = {}
    for record in sorted(rows, key=lambda x: (x["launched"], x["finished"])):
        key, spec = plan[record["job"]]
        device = int(record["gpu"])
        start = dt.datetime.fromisoformat(record["launched"])
        finish = dt.datetime.fromisoformat(record["finished"])
        seconds = int(record["seconds"])
        assert start <= finish and seconds == (finish - start).total_seconds()
        assert device not in last or last[device] <= start, (device, record["job"])
        assert record["study"] == key and record["stage"] == spec.stage
        last[device] = finish
        n = int(record["committed_train_tokens"])
        ok = record["outcome"] == "ok"
        if ok:
            assert spec.name not in status
            status.add(spec.name)
        if ok and spec.stage == "train":
            assert n == int(spec.command[spec.command.index("--budget") + 1])
        else:
            assert n == 0
        for counter in (by_gpu[device], scopes[key]):
            counter.update(
                assigned_seconds=seconds,
                completed=int(ok),
                retries_or_stops=int(not ok),
                trainings=int(ok and spec.stage == "train"),
                train_tokens=n,
            )
        span[key].extend([start, finish])
    if not available:
        assert status == set(plan), sorted(set(plan) - status)[:5]
    for key, times in span.items():
        scopes[key]["elapsed_seconds"] = int((max(times) - min(times)).total_seconds())
    return dict(
        complete=status == set(plan),
        by_study={k: dict(v) for k, v in sorted(scopes.items())},
        by_gpu={str(k): dict(v) for k, v in sorted(by_gpu.items())},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--available", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    root = args.results
    plan = graph(root, args.available)
    ledger = root / "execution.csv"
    if args.verify:
        data = list(table(ledger))
    else:
        raw = (RUNS / "logs/jobs/workflow.jsonl").read_text().splitlines()
        data = list(timestamps((json.loads(s) for s in raw), plan))
    info = summarize(data, plan, args.available)
    print(json.dumps(info))
    if args.available:
        return
    if args.verify:
        assert info == load(root / "execution.json")
        if (RUNS / "logs/jobs/workflow.jsonl").is_file():
            raw = (RUNS / "logs/jobs/workflow.jsonl").read_text().splitlines()
            same(ledger, timestamps((json.loads(s) for s in raw), plan))
    else:
        csv_file(ledger, data)
        save(root / "execution.json", info)


if __name__ == "__main__":
    main()
