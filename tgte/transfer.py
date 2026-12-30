"""One fixed valid_unseen room per ALFWorld family. Keep these data separate from WebShop."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tgte.browser import Browser
from tgte.core import N, digest, read, write
from tgte.report import POLICIES
from tgte.solve import Model, action, jobs_for, model_info, prompt
from tgte.study import original

SYSTEM = (
    "You control a text game. Complete the household task in the room. Reply with exactly one valid command, "
    "without a prefix or explanation. Use the exact numbered names from the observations. "
    "Command syntax: go to PLACE, open PLACE, close PLACE, take OBJECT from PLACE, put OBJECT in/on PLACE, "
    "clean OBJECT with PLACE, heat OBJECT with PLACE, cool OBJECT with PLACE, use OBJECT, "
    'examine OBJECT, inventory, look. Write "in/on" literally. You can carry one item at a time. '
    "Walk to a place before interacting there. A closed container must be opened to look inside. "
    "If a command has no effect, try something different. Keep track of what you already checked."
)
LIMIT = 30


def commands(rows, replay=False):
    return [
        [i, [j["task"], j.get("edit"), j["seed"]], [s["action"] for s in j["steps"]] if replay else []]
        for i, j in enumerate(rows)
    ]


def play(model, browser, jobs):
    frames = browser.send(commands(jobs))
    rows = [dict(**j, frames=f, steps=[]) for j, f in zip(jobs, frames, strict=True)]
    for turn in range(LIMIT):
        active = [i for i, r in enumerate(rows) if not r["frames"][-1]["done"]]
        if not active:
            break
        calls = model.generate(
            [prompt(rows[i], SYSTEM, LIMIT) for i in active],
            [[jobs[i]["seed"], turn] for i in active],
            max_tokens=24,
        )
        for i, c in zip(active, calls, strict=True):
            rows[i]["steps"].append(dict(**c, action=action(c["raw"])))
        states = browser.send([[i, None, [rows[i]["steps"][-1]["action"]]] for i in active])
        for i, f in zip(active, states, strict=True):
            rows[i]["frames"].extend(f)
    return rows


def run(folder, policy, tasks):
    info = model_info(policy, env="alfworld")
    jobs = list(jobs_for(original(tasks), "alf-probe", policy))
    path = folder / (policy + ".json")
    fingerprint = digest([info, jobs, SYSTEM, LIMIT])
    if path.exists():
        if read(path)["key"] != fingerprint:
            raise RuntimeError("Checkpoint does not match")
        return
    with Browser("alfworld") as browser:
        model = Model(info)
        start = time.monotonic()
        rows = play(model, browser, jobs)
        elapsed = time.monotonic() - start
        print(policy, sum(r["frames"][-1]["won"] for r in rows), "wins", elapsed, flush=True)
        write(path, dict(key=fingerprint, model=info, rows=rows, seconds=elapsed))


def replay_rows(rows):
    with Browser("alfworld") as browser:
        if browser.send(commands(rows, True)) != [r["frames"] for r in rows]:
            raise RuntimeError("ALF replay mismatch")


def report(folder, tasks):
    result = {}
    batches = []
    for policy in POLICIES:
        batch = read(folder / (policy + ".json"))
        jobs = list(jobs_for(original(tasks), "alf-probe", policy))
        rows = batch["rows"]
        assert batch["key"] == digest([batch["model"], jobs, SYSTEM, LIMIT])
        for j, r in zip(jobs, rows, strict=True):
            assert all(j[k] == r[k] for k in j)
            assert len(r["steps"]) <= LIMIT and (r["frames"][-1]["done"] or len(r["steps"]) == LIMIT)
            assert all(action(s["raw"]) == s["action"] for s in r["steps"])
        batches.extend(rows[i : i + 16] for i in range(0, len(rows), 16))
        ids = [t["id"] for t in tasks]
        by_task = {
            t["family"]: sum(r["frames"][-1]["won"] for r in rows if r["task"]["id"] == t["id"])
            for t in tasks
        }
        result[policy] = dict(
            episodes=len(ids) * N,
            wins=sum(by_task.values()),
            replayed=len(rows),
            by_task=by_task,
            weight={k: v for k, v in batch["model"].items() if k not in ("path", "adapter")},
            gpu_seconds=batch["seconds"],
            steps=sum(len(r["steps"]) for r in rows),
            output_tokens=sum(s["output_tokens"] for r in rows for s in r["steps"]),
        )
        print(policy, result[policy]["wins"], by_task, flush=True)
    with ThreadPoolExecutor(max_workers=12) as workers:
        list(workers.map(replay_rows, batches))
    write(Path("results/alfworld/summary.json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--policy", choices=POLICIES)
    args = p.parse_args()
    tasks = read("configs/alfworld.json")
    assert len({t["family"] for t in tasks}) == len(tasks) == 6
    if args.policy:
        run(args.folder, args.policy, tasks)
    else:
        report(args.folder, tasks)
