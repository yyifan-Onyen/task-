"""Screen and score ALFWorld goals with the original TextWorld success predicate."""

import argparse
import gzip
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

from tgte.browser import Browser
from tgte.core import TEMPERATURE, digest, read, write
from tgte.lete_grpo import lock
from tgte.lete_pool import SIZES, R, W, frozen
from tgte.lete_solve import Solver
from tgte.lete_table import summarize
from tgte.solve import action, jobs_for, model_info
from tgte.transfer import LIMIT, SYSTEM, play

A = W / "alf"
WORKERS = 5


class ParallelHomes(ExitStack):
    def __enter__(self):
        super().__enter__()
        self.browsers = [self.enter_context(Browser("lete-alf")) for _ in range(WORKERS)]
        self.pool = self.enter_context(ThreadPoolExecutor(WORKERS))
        return self

    def send(self, commands):
        # The eight copies of a task share one PDDL compilation cache but separate native states.
        parts = [[] for _ in self.browsers]
        result = [None] * len(commands)
        for k, c in enumerate(commands):
            parts[(c[0] // 8) % WORKERS].append((k, c))
        futures = [
            (p, self.pool.submit(b.send, [c for _, c in p]))
            for p, b in zip(parts, self.browsers, strict=True)
            if p
        ]
        for p, f in futures:
            for (k, _), res in zip(p, f.result(), strict=True):
                result[k] = res
        return result


def execute(size, stage, blocks):
    info = model_info(size + "-lora", env="alfworld")
    tag = "lete-" + stage
    solver = None
    with ParallelHomes() as browser:
        for name, variants in blocks:
            path = W / stage / size / (name + ".json")
            jobs = list(jobs_for(variants, tag, info["policy"]))
            key = digest([info, tag, TEMPERATURE, SYSTEM, LIMIT, jobs])
            with lock(path) as acquired:
                if not acquired:
                    continue
                if path.exists():
                    assert read(path)["key"] == key
                    continue
                if solver is None:
                    solver = Solver(info)
                start = time.monotonic()
                rows = play(solver, browser, jobs)
                seconds = time.monotonic() - start
                write(
                    path,
                    dict(
                        key=key,
                        model=info,
                        phase=tag,
                        rows=rows,
                        seconds=seconds,
                        gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                    ),
                )
                print(
                    path,
                    len(rows),
                    sum(r["frames"][-1]["won"] for r in rows),
                    round(seconds, 2),
                    flush=True,
                )


def checked_batch(path, info, variants, stage):
    batch = read(path)
    tag = "lete-" + stage
    jobs = list(jobs_for(variants, tag, info["policy"]))
    assert batch["key"] == digest([info, tag, TEMPERATURE, SYSTEM, LIMIT, jobs])
    assert batch["model"] == info and batch["phase"] == tag
    cost = Counter(episodes=len(jobs), seconds=batch["seconds"])
    wins = [0] * len(variants)
    for k, (row, job) in enumerate(zip(batch["rows"], jobs, strict=True)):
        assert all(row[field] == v for field, v in job.items())
        assert len(row["steps"]) + 1 == len(row["frames"]) <= LIMIT + 1
        assert not any(f["done"] for f in row["frames"][:-1])
        assert job["instruction"] in row["frames"][0]["obs"].lower()
        assert row["frames"][-1]["won"] or len(row["steps"]) == LIMIT
        wins[k // 8] += int(row["frames"][-1]["won"])
        for j, s in enumerate(row["steps"]):
            assert s["seed"] == int(digest([row["seed"], j])[:8], 16)
            assert action(s["raw"]) == s["action"]
            for field in ("input_tokens", "output_tokens"):
                cost[field] += s[field]
    return wins, cost


def candidates():
    result = {}
    for task in read(A / "candidates.json"):
        m = read(A / "menus" / (digest(task["id"])[:16] + ".json"))
        if m["choices"]:
            result[task["id"]] = m
    return result


def variant(m, j):
    choice = m["choices"][j] if j is not None else None
    return dict(
        task=m["task"],
        edit=choice["edit"] if choice else None,
        instruction=choice["instruction"] if choice else m["task"]["original"],
    )


def blocks(stage):
    menus = candidates()
    if stage == "alf-screen":
        variants = [variant(m, None) for m in menus.values()]
    else:
        variants = [
            variant(menus[i], j)
            for i in read(R / "alf-split.json")["train"]
            for j in range(len(menus[i]["choices"]))
        ]
    for k in range(0, len(variants), WORKERS):
        yield f"{k:04}", variants[k : k + WORKERS]


def floor(i):
    return i.split("/")[1].split("-")[-1]


def select(menus, wins, changed):
    chosen = []
    seen = set()
    for i in menus:
        key = tuple(i.split("/")[1].split("-")[1:])
        if min(wins[s][i][0] for s in SIZES) >= 5 and not changed[i] and key not in seen:
            chosen.append(i)
            seen.add(key)
    test = [i for i in chosen if i.startswith("valid_unseen/")][:24]
    other = [i for i in chosen if i.startswith("train/")]
    # Reserve complete floor plans in a deterministic order until the test set is full.
    for f in sorted(set(map(floor, other)), key=lambda f: digest(["reserve", f])):
        if len(test) >= 24:
            break
        test.extend(i for i in other if floor(i) == f)
    test = test[:24]
    reserved = set(map(floor, test))
    train = [i for i in other if floor(i) not in reserved][:48]
    print("eligible", len(chosen), "train", len(train), "test", len(test), "reserved", sorted(reserved))
    assert len(test) == 24 and len(train) == 48
    return dict(train=train, test=test)


def collect(stage):
    menus = candidates()
    wins, results = {}, {}
    changed = Counter()
    for s in SIZES:
        info = model_info(s + "-lora", env="alfworld")
        ys = {}
        cost = Counter()
        for name, v in blocks(stage):
            path = W / stage / s / (name + ".json")
            scores, c = checked_batch(path, info, v, stage)
            for x, y in zip(v, scores, strict=True):
                ys.setdefault(x["task"]["id"], []).append(y)
            cost.update(c)
            if stage == "alf-screen":
                for r in read(path)["rows"]:
                    if r["frames"][-1]["won"] and any(
                        t["action"].startswith(("clean ", "cool ", "heat ")) for t in r["steps"]
                    ):
                        changed[r["task"]["id"]] += 1
        wins[s] = ys
        results[s] = dict(wins=ys, cost=cost, weight=info["adapter_sha256"])
        if stage == "alf-table":
            results[s]["train"] = summarize(ys, list(ys))
        print(s, len(ys), cost)
    if stage == "alf-screen":
        results["operations_on_original"] = changed
        all_m = [read(A / "menus" / (digest(t["id"])[:16] + ".json")) for t in read(A / "candidates.json")]
        results["verification"] = Counter(
            m.get("excluded", "passed" if m["choices"] else "failed-replay-or-coverage") for m in all_m
        )
        write(R / "alf-screen.json", results)
        split = select(menus, wins, changed)
        frozen(R / "alf-split.json", split)
        with gzip.GzipFile(R / "alf-verified.json.gz", "wb", mtime=0) as f:
            f.write(
                json.dumps({i: menus[i] for i in sum(split.values(), [])}, separators=(",", ":")).encode()
            )
    else:
        write(R / "alf-table.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("alf-screen", "alf-table"))
    p.add_argument("size", nargs="?")
    a = p.parse_args()
    if a.size:
        execute(a.size, a.stage, blocks(a.stage))
    else:
        collect(a.stage)
