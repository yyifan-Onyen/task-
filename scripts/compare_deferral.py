"""Audit and compare the no-prefix deferral control with the two paired primary arms."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from scripts.analyze import summarize_test, summarize_train
from scripts.deferral import control_jobs, definition, prepare, study
from scripts.ledgers import ledgers
from scripts.reproduce import check_equal, read_ledger
from tgte.exposure import exposure_summary
from tgte.io import load, save
from tgte.metrics import csv_file, evaluations
from tgte.portable import verify_training
from tgte.study import protocol


def audit_control(cfg, extended, root):
    from tgte.audit import audit_run, audit_test

    main = load(root / "audit.json")
    assert main["full"] and all(j.done() for j in control_jobs(cfg, extended))
    prepare(cfg)
    init = {(r["model"], r["seed"]): r["initial"] for r in main["training"]}
    reset = {(r["env"], r["part"]): r["initial_states"] for r in main["evaluation"]}
    train = []
    tests = []
    for size in cfg["models"]:
        for env in cfg["envs"]:
            for seed in cfg["seeds"]:
                row = audit_run(cfg, size, env, "deferred", seed)
                assert (
                    not row["replayed"]
                    and not row["continued_groups"]
                    and row["initial"] == init[size, seed]
                )
                assert not set(row["events"]).intersection({"advance", "rollback", "invalid_replay"})
                train.append(row)
                for part in ["test", "extended"] if extended and env == "sciworld" else ["test"]:
                    record = audit_test(cfg, size, env, "deferred", seed, part=part)
                    assert record["initial_states"] == reset[env, part] and record["policy"] == row["final"]
                    tests.append(record)
                print(size, env, seed, "supplementary control checked", flush=True)
    total = len(cfg["seeds"])
    assert len(train) == 6 * total and len(tests) == (8 if extended else 6) * total
    detail = dict(
        full=True, token_check=True, training=train, evaluation=tests, seeds=cfg["seeds"], extended=extended
    )
    save(root / "deferral/audit.json", detail)


def control_outcomes(cfg, extended):
    for size in cfg["models"]:
        for env in cfg["envs"]:
            for seed in cfg["seeds"]:
                parts = ["test", "extended"] if extended and env == "sciworld" else ["test"]
                yield from evaluations(size, env, "deferred", seed, parts)


def compare(cfg, extended, root, output):
    main = read_ledger(root / "test_episodes.csv.gz", protocol())
    extra = read_ledger(root / "deferral/test_episodes.csv.gz", cfg, include_base=False, extended=extended)
    assert set(main).isdisjoint(extra)
    ledger = main | extra

    def source(size, env, arm, seed, parts):
        for part in parts:
            yield from ledger[size, env, arm, seed, part]

    matched = dict(cfg, arms=["baseline", "self", "deferred"])
    return summarize_test(
        matched, output, source=source, contrasts=definition()["comparison"], extended=extended
    )


def analyze(cfg, extended, root, workers):
    out = root / "deferral"
    audit_control(cfg, extended, root)
    rows = summarize_train(cfg, out, workers)
    csv_file(out / "test_episodes.csv.gz", control_outcomes(cfg, extended))
    results = compare(cfg, extended, root, out)
    summary = dict(seeds=cfg["seeds"], extended=extended, **rows, **results)
    save(out / "summary.json", summary)
    ledgers(out, starts=root / "task_starts.csv", expected=len(cfg["seeds"]) * 6)


def reproduce(root):
    out = root / "deferral"
    ref = load(out / "summary.json")
    cfg = study(len(ref["seeds"]))
    assert cfg["seeds"] == ref["seeds"]
    primary = load(root / "summary.json")
    init = {(r["model"], r["seed"]): r["initial_adapter"] for r in primary["training"]}
    assert {(r["model"], r["env"], r["arm"], r["seed"]) for r in ref["training"]} == {
        (m, e, "deferred", s) for m in cfg["models"] for e in cfg["envs"] for s in cfg["seeds"]
    }
    for r in ref["training"]:
        assert not r["continued_groups"] and not r["replay_actions"]
        assert (
            r["initial_adapter"] == init[r["model"], r["seed"]]
            and r["final_adapter"] != r["initial_adapter"]
        )
    count = verify_training(out, ref, cfg)
    expected = list(exposure_summary(out, starts=root / "task_starts.csv"))
    check_equal(expected, load(out / "exposure.json"), "exposure")
    with tempfile.TemporaryDirectory() as d:
        result = compare(cfg, ref["extended"], root, Path(d))
    for k, data in result.items():
        check_equal(data, ref[k], k)
    print("Validated the deferral control,", count, "training slots and all matched estimates")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--extended", action="store_true")
    p.add_argument("--n-seeds", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--reproduce", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for the offline audit")
    if not args.reproduce:
        analyze(study(args.n_seeds), args.extended, args.results, args.workers)
    reproduce(args.results)
