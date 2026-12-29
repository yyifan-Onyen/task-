"""Audit available artifacts while running, or require the full frozen matrix."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

from tgte.audit import (
    audit_initial,
    audit_nominations,
    audit_run,
    audit_selection,
    audit_test,
    verify_splits,
)
from tgte.io import save
from tgte.study import RUNS, protocol


def main():
    parser = argparse.ArgumentParser()
    stages = ["prepare", "train", "test", "extended"]
    parser.add_argument("--stages", nargs="+", choices=stages, default=stages)
    parser.add_argument(
        "--available", action="store_true", help="Skip unfinished entries. Never marks a study complete."
    )
    parser.add_argument("--fast", action="store_true", help="Skip re-tokenization only")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--out", type=Path, default=RUNS / "checks")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    start = time.monotonic()
    plan = protocol()
    seeds = plan["seeds"] if not args.seeds else args.seeds
    assert set(seeds) <= set(plan["seeds"])
    summary = dict(
        splits=verify_splits(),
        full=False,
        token_check=not args.fast,
        preparation={},
        training=[],
        evaluation=[],
        skipped=[],
    )
    initializers = defaultdict(set)
    test_states = defaultdict(set)

    def include(f):
        if f.is_file():
            return True
        if not args.available:
            raise FileNotFoundError(f)
        summary["skipped"].append(str(f.relative_to(RUNS)))
        return False

    for size in plan["models"]:
        for env in plan["envs"]:
            name = f"{size}-{env}"
            folder = RUNS / size / env
            if "prepare" in args.stages and include(folder / "train/summary.json"):
                grouped, info = audit_initial(folder, size, env, decode=not args.fast)
                summary["preparation"][name] = cell = {"initial": info}
                choices = None
                if include(folder / "nominations/summary.json"):
                    choices, cell["nominations"] = audit_nominations(folder, grouped)
                for arm in ("self", "reference"):
                    if include(folder / arm / "selection.json"):
                        cell[arm] = audit_selection(
                            folder, size, arm, grouped, choices, decode=not args.fast
                        )
                if cell.keys() >= {"self", "reference"}:
                    assert cell["self"]["slots"] == cell["reference"]["slots"] == info["candidates"]
                print(name, "preparation OK", list(cell), round(time.monotonic() - start, 1), flush=True)
            variants = [(arm, seed) for seed in seeds for arm in plan["arms"]]
            if "train" in args.stages:
                for arm, seed in variants:
                    if not include(folder / arm / f"seed-{seed}/complete.json"):
                        continue
                    checked = audit_run(plan, size, env, arm, seed, decode=not args.fast)
                    summary["training"].append(checked)
                    initializers[size, seed].add(checked["initial"])
                    print(name, arm, seed, "training OK", round(time.monotonic() - start, 1), flush=True)
            for part in ("test", "extended"):
                if part not in args.stages or (part == "extended" and env != "sciworld"):
                    continue
                for arm, seed in [("base", None), *variants]:
                    path = folder if arm == "base" else folder / arm / f"seed-{seed}"
                    if not include(path / part / "summary.json"):
                        continue
                    checked = audit_test(plan, size, env, arm, seed, decode=not args.fast, part=part)
                    summary["evaluation"].append(checked)
                    test_states[env, part].add(checked["initial_states"])
                print(name, part, "evaluation checks", round(time.monotonic() - start, 1), flush=True)
    assert all(len(s) == 1 for s in initializers.values()), "LoRA initializations differ between arms"
    assert all(len(s) == 1 for s in test_states.values()), "Test initial states differ between policies"
    summary["full"] = (
        not args.available and not args.fast and seeds == plan["seeds"] and set(args.stages) == set(stages)
    )
    summary["elapsed"] = time.monotonic() - start
    path = args.out / ("audit.json" if summary["full"] else "audit-partial.json")
    save(path, summary)
    print(
        "AUDIT",
        path,
        "full",
        summary["full"],
        "runs",
        len(summary["training"]),
        "evaluations",
        len(summary["evaluation"]),
        "skipped",
        len(summary["skipped"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
