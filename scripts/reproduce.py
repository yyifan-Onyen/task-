"""Reproduce the reported table and paired intervals from the portable episode ledger.

No weights, simulator, network service, PyTorch installation or GPU is needed.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

from tgte.exposure import exposure_summary
from tgte.io import load
from tgte.metrics import evaluate_cell
from tgte.portable import verify_training
from tgte.splits import tasks
from tgte.statistics import macro, strata_for
from tgte.study import protocol, training_config


def check_equal(predicted, observed, key="summary"):
    if isinstance(predicted, dict):
        assert predicted.keys() == observed.keys(), key
        for k, v in predicted.items():
            check_equal(v, observed[k], f"{key}.{k}")
    elif isinstance(predicted, (list, tuple)):
        assert len(predicted) == len(observed), key
        for i, (v, w) in enumerate(zip(predicted, observed, strict=True)):
            check_equal(v, w, f"{key}[{i}]")
    elif isinstance(predicted, float):
        assert math.isclose(predicted, observed, abs_tol=1e-10, rel_tol=1e-10), (key, predicted, observed)
    else:
        assert predicted == observed, (key, predicted, observed)


def read_ledger(path, plan, *, include_base=True, extended=True, primary_only=False):
    ledger = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        for record in csv.DictReader(f):
            if primary_only and record["part"] == "extended":
                assert not extended and record["env"] == "sciworld"
                continue
            for k in ("success", "actions", "tokens", "at_limit", "opportunity"):
                record[k] = int(record[k])
            record["reward"] = float(record["reward"])
            record["seed"] = int(record["seed"]) if record["seed"] else None
            assert -1 <= record["reward"] <= 1 and record["success"] in [0, 1]
            assert not record["success"] or record["reward"] == 1.0
            key = tuple(record[k] for k in ("model", "env", "arm", "seed", "part"))
            ledger[key].append(record)
    valid = set()
    for model in plan["models"]:
        for env in plan["envs"]:
            for part in ["test", "extended"] if extended and env == "sciworld" else ["test"]:
                items = tasks(env, part)
                labels = strata_for(items)
                for arm in ["base", *plan["arms"]] if include_base else plan["arms"]:
                    for seed in [None] if arm == "base" else plan["seeds"]:
                        key = model, env, arm, seed, part
                        valid.add(key)
                        assert len(ledger[key]) == len(items), key
                        for r, t, label in zip(ledger[key], items, labels, strict=True):
                            assert r["task_id"] == t["id"] and r["family"] == t["family"]
                            assert r["stratum"] == label and 1 <= r["actions"] <= t["limit"]
                            assert r["tokens"] >= r["actions"] and r["opportunity"] in (0, 1)
                            assert r["at_limit"] in (0, 1) and not (r["success"] and r["at_limit"])
                            if r["at_limit"]:
                                assert r["actions"] == t["limit"]
    assert valid == set(ledger)
    return ledger


def verify_costs(summary, plan):
    trained = summary["training"]
    assert len(trained) == 54
    seen = set()
    hashes = defaultdict(set)
    for r in trained:
        key = tuple(r[k] for k in ("model", "env", "arm", "seed"))
        assert key not in seen
        seen.add(key)
        cfg = training_config(plan, *key)
        assert r["generated"] == r["budget"] == cfg["budget"]
        assert 0 < r["signal_tokens"] <= r["full_group_tokens"] <= r["generated"]
        assert r["initial_adapter"] != r["final_adapter"]
        hashes[r["model"], r["seed"]].add(r["initial_adapter"])
    assert all(len(s) == 1 for s in hashes.values())
    assert seen == {
        (m, e, a, s)
        for m in plan["models"]
        for e in plan["envs"]
        for a in plan["arms"]
        for s in plan["seeds"]
    }
    for initial in summary["initial"]:
        selectors = [
            r for r in summary["selection"] if (r["model"], r["env"]) == (initial["model"], initial["env"])
        ]
        assert len(selectors) == 2
        for r in selectors:
            assert r["slots"] == initial["selector_calls"]
            assert r["probes"] == (r["slots"] - r["rejected"]) * plan["group"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="Recompute the original six comparisons from test episodes alone",
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    plan = protocol()
    if args.primary_only:
        data = load(args.results / "primary.json")
    else:
        from scripts.analyze import primary_results

        data = load(args.results / "summary.json")
        verify_costs(data, plan)
        check_equal(primary_results(data), load(args.results / "primary.json"), "primary")
    if not args.primary_only and (args.results / "train_episodes.csv.gz").is_file():
        count = verify_training(args.results, data, plan)
        check_equal(list(exposure_summary(args.results)), load(args.results / "exposure.json"), "exposure")
        print("Checked", count, "training trajectory slots, update counts and exact encounters")
    ledger = read_ledger(
        args.results / "test_episodes.csv.gz",
        plan,
        extended=not args.primary_only,
        primary_only=args.primary_only,
    )
    print("Checked", sum(map(len, ledger.values())), "held-out episodes")

    def reader(model, env, arm, seed, parts):
        for part in parts:
            yield from ledger[model, env, arm, seed, part]

    rates = []
    aggregate = []
    effects = []
    draws = defaultdict(list)
    for size in plan["models"]:
        for env in plan["envs"]:
            for pop in ["main", "full"] if not args.primary_only and env == "sciworld" else ["main"]:
                runs, averages, comparisons = evaluate_cell(plan, size, env, pop, source=reader)
                rates.extend(runs)
                aggregate.extend(averages)
                for result, x, y in comparisons:
                    effects.append(result)
                    if pop == "main":
                        draws[result["first"], result["second"]].append((result, x, y))
                primary = comparisons[0][0]
                print(
                    size,
                    env,
                    pop,
                    f"self vs baseline {100 * primary['delta']:+.2f} pp",
                    f"95% [{100 * primary['ci'][0]:+.2f}, {100 * primary['ci'][1]:+.2f}]",
                )
    avg = [dict(first=a, second=b, **macro(*zip(*entries))) for (a, b), entries in draws.items()]
    for key, expected in [
        ("test_by_seed", rates),
        ("rates", aggregate),
        ("contrasts", effects),
        ("macro", avg),
    ]:
        check_equal(expected, data[key], key)
    for r in avg:
        print(
            "Equal-weight mean",
            r["first"],
            "vs",
            r["second"],
            f"{100 * r['left']:.2f}% vs {100 * r['right']:.2f}%",
            f"({100 * r['delta']:+.2f} pp, 95% [{100 * r['ci'][0]:+.2f}, {100 * r['ci'][1]:+.2f}])",
        )
    print("All counts, paired success-rate differences and intervals reproduced.")


if __name__ == "__main__":
    main()
