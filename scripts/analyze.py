"""Generate reproducible tabular results after a successful offline audit."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tgte.io import load, save
from tgte.metrics import csv_file, evaluate_cell, evaluations, preparation, training
from tgte.statistics import macro
from tgte.study import RUNS, protocol


def handle_run(args):
    return training(*args)


def summarize_prepare(plan, out):
    base = []
    selections = []
    tasks = []
    for size in plan["models"]:
        for env in plan["envs"]:
            a, b, c = preparation(size, env)
            base.append(a)
            selections.extend(b)
            tasks.extend(c)
    csv_file(out / "initial.csv", base)
    csv_file(out / "selection.csv", selections)
    csv_file(out / "task_starts.csv", tasks)
    return dict(initial=base, selection=selections)


def summarize_train(plan, out, workers):
    jobs = [
        (size, env, arm, seed)
        for size in plan["models"]
        for env in plan["envs"]
        for arm in plan["arms"]
        for seed in plan["seeds"]
    ]
    training_rows = []
    trajectory = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (r, curve) in enumerate(pool.map(handle_run, jobs), 1):
            training_rows.append(r)
            trajectory.extend(curve)
            print("Training metrics", i, "/", len(jobs), flush=True)
    csv_file(out / "training.csv", training_rows)
    csv_file(out / "learning_curve.csv", trajectory)
    return dict(training=training_rows, curve=trajectory)


def ledger(plan, *, extended=True):
    for size in plan["models"]:
        for env in plan["envs"]:
            parts = ["test", "extended"] if extended and env == "sciworld" else ["test"]
            for arm in ["base", *plan["arms"]]:
                for seed in [None] if arm == "base" else plan["seeds"]:
                    yield from evaluations(size, env, arm, seed, parts)


def summarize_test(plan, out, *, source=evaluations, contrasts=None, extended=True):
    per_seed = []
    means = []
    effects = []
    resamples = defaultdict(list)
    for size in plan["models"]:
        for env in plan["envs"]:
            for pop in ["main", "full"] if extended and env == "sciworld" else ["main"]:
                runs, averages, comparisons = evaluate_cell(plan, size, env, pop, source, contrasts)
                per_seed.extend(runs)
                means.extend(averages)
                for rec, t, b in comparisons:
                    effects.append(rec)
                    if pop == "main":
                        resamples[rec["first"], rec["second"]].append((rec, t, b))
                print("Paired comparisons", size, env, pop, flush=True)
    overall = [dict(first=a, second=b, **macro(*zip(*entries))) for (a, b), entries in resamples.items()]
    csv_file(out / "test_by_seed.csv", per_seed)
    csv_file(out / "success.csv", means)
    scalar = [{k: v for k, v in row.items() if not isinstance(v, list)} for row in effects]
    paired = []
    for item, row in zip(scalar, effects, strict=True):
        for k in ("ci", "joint_ci", "seed_range", "leave_one"):
            item[k + "_lo"], item[k + "_hi"] = row[k]
        for pair in row["paired"]:
            paired.append({k: row[k] for k in ["model", "env", "population", "first", "second"]} | pair)
    csv_file(out / "contrasts.csv", scalar)
    csv_file(out / "paired.csv", paired)
    if source is evaluations:
        csv_file(out / "test_episodes.csv.gz", ledger(plan, extended=extended))
    return dict(test_by_seed=per_seed, rates=means, contrasts=effects, macro=overall)


def primary_results(data):
    """Keep the original held-out set accessible separately from the expanded sample."""
    return {
        key: [row for row in data[key] if row["population"] == "main"]
        for key in ("test_by_seed", "rates", "contrasts")
    } | {"macro": data["macro"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    p = protocol()
    data = summarize_prepare(p, args.out)
    if args.prepare_only:
        save(args.out / "preparation.json", data)
    else:
        audit = load(RUNS / "checks/audit.json")
        assert audit["full"] and len(audit["training"]) == 54 and len(audit["evaluation"]) == 80
        data.update(summarize_train(p, args.out, args.workers))
        data.update(summarize_test(p, args.out))
        save(args.out / "primary.json", primary_results(data))
        save(args.out / "summary.json", data)
        save(args.out / "audit.json", audit)
    print("Saved", args.out, f"in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
