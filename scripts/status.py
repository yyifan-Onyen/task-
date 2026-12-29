"""Show throughput and completeness without reading any evaluation scores."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from tgte.io import load
from tgte.study import RUNS, STAGES, jobs, protocol


def active():
    workflow = RUNS / "logs/jobs/workflow.jsonl"
    pids = {}
    if not workflow.is_file():
        return pids
    for line in workflow.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event["action"] == "begin":
            pids.clear()
        if event["action"] in ("launched", "inherited"):
            pids[event["gpu"]] = event
        if event["action"] in ("finished", "error", "interrupted", "available"):
            pids.pop(event["gpu"], None)
    return pids


def progress(plan):
    summary = Counter(j.stage for j in plan)
    done = Counter(j.stage for j in plan if j.done())
    look = {j.name: j for j in plan}
    workers = active()
    cost = generated = updates = 0
    speeds = {}
    for job in plan:
        if job.stage != "train":
            continue
        budget = int(job.command[job.command.index("--budget") + 1])
        cost += budget
        path = job.output.parent
        if job.done():
            run = load(job.output)
            generated += run["generated"]
            updates += run["updates"]
        elif path.is_dir():
            steps = [load(f) for f in sorted((path / "steps").glob("*.json"))]
            if not steps:
                continue
            used = steps[-1]["token_end"]
            generated += used
            updates += sum(int(x["stats"]["updated"]) for x in steps)
            recent = steps[-15:]
            dt = sum(r["rollout_seconds"] + r["stats"]["update_seconds"] for r in recent)
            speed = (used - recent[0]["token_start"]) / max(0.01, dt)
            speeds[job.name] = dict(
                used=used,
                percent=round(100 * used / budget, 2),
                tps=round(speed, 1),
                eta_min=round((budget - used) / speed / 60, 1),
            )
    by_gpu = {}
    for gpu, worker in sorted(workers.items()):
        name = worker["job"]
        record = dict(job=name, pid=worker["pid"], alive=Path("/proc", str(worker["pid"])).exists())
        if name in speeds:
            record.update(speeds[name])
        if name in look and look[name].stage in ("test", "extended"):
            record["shards"] = len(list(look[name].output.parent.glob("*.json.gz")))
        log = RUNS / "logs/jobs" / (name + ".log")
        if log.exists():
            record["log_age_s"] = round(time.time() - log.stat().st_mtime)
        by_gpu[gpu] = record
    return dict(
        stages={k: [done[k], summary[k]] for k in STAGES},
        generated=generated,
        budget=cost,
        updates=updates,
        percent=round(100 * generated / max(1, cost), 3),
        workers=by_gpu,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    state = progress(jobs(protocol()))
    if args.json:
        print(json.dumps(state))
    else:
        print(" ".join(f"{k}={a}/{b}" for k, (a, b) in state["stages"].items()))
        print(
            f"GRPO {state['generated']:,}/{state['budget']:,} tokens ({state['percent']:.2f}%), {state['updates']} updates"
        )
        for gpu, rec in state["workers"].items():
            print(f"GPU {gpu}", *(f"{k}={v}" for k, v in rec.items()))
