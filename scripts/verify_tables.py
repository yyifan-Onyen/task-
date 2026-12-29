"""Cross-check exported CSV, compact audit and JSON records on the CPU."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from tgte.exposure import run_key, table
from tgte.io import load
from tgte.reissues import verify_reissues
from tgte.splits import tasks
from tgte.study import protocol


def same(path, rows):
    count = 0
    for i, (actual, record) in enumerate(zip(table(path), rows, strict=True), 2):
        expected = {k: "" if v is None else str(v) for k, v in record.items()}
        assert actual == expected, (path, i, {k for k in actual if expected.get(k) != actual[k]})
        count += 1
    assert count, path


def preparation(root):
    cfg = protocol()
    prep = load(root / "preparation.json")
    same(root / "initial.csv", prep["initial"])
    same(root / "selection.csv", prep["selection"])
    rows = defaultdict(dict)
    for r in table(root / "task_starts.csv"):
        key = r["model"], r["env"], r["arm"]
        task = r["task_id"]
        assert task not in rows[key] and int(r["quota"]) <= 2
        assert int(r["verified"]) + int(r["rejected"]) <= int(r["quota"])
        assert len(r["original_rewards"].split("|")) == cfg["group"]
        depth = int(r["depth"])
        if depth:
            assert depth == int(r["label"][1:]) and r["label"][0] in "ABCD"
            assert len(r["rewards"].split("|")) == cfg["group"] and int(r["verified"])
            assert int(r["successful_source"]) or int(r["wins"]) > 0
            assert int(r["difference_pairs"]) or int(r["wins"])
            assert int(r["immediate_pairs"]) <= int(r["difference_pairs"])
        else:
            assert r["reason"] == "origin" and not r["label"] and not r["rewards"]
        deferred = (
            not depth and not int(r["original_wins"]) and len(set(r["original_rewards"].split("|"))) == 1
        )
        assert int(r["deferred"]) == int(deferred)
        rows[key][task] = r
    assert len(rows) == len(prep["selection"]) == len(prep["initial"]) * 2
    for data in prep["initial"]:
        m, e = data["model"], data["env"]
        left, right = rows[m, e, "self"], rows[m, e, "reference"]
        assert set(left) == set(right) == {t["id"] for t in tasks(e, "train")}
        for key in left:
            assert all(
                left[key][k] == right[key][k] for k in ("original_rewards", "original_wins", "quota")
            )
        dist = Counter(int(r["original_wins"]) for r in left.values())
        assert len(left) == data["tasks"] and dist[0] == data["all_fail"] and dist[4] == data["all_success"]
        assert data["mixed"] == len(left) - dist[0] - dist[4]
        assert sum(k * v for k, v in dist.items()) == data["initial_wins"]
    for entry in prep["selection"]:
        current = list(rows[entry["model"], entry["env"], entry["arm"]].values())
        chosen = [r for r in current if int(r["depth"]) > 0]
        depth = [int(r["depth"]) for r in chosen]
        assert (median(depth) if depth else 0) == entry["median_depth"]
        assert (mean(depth) if depth else 0) == entry["mean_depth"]
        assert len(chosen) == entry["selected"]
        for key in ("deferred", "verified", "rejected", "slots"):
            assert sum(int(x["quota" if key == "slots" else key]) for x in current) == entry[key]
        for name, field in (("immediate", "immediate_pairs"), ("active", "difference_pairs")):
            assert sum(int(r[field]) > 0 for r in chosen) == entry[name]
        assert sum(not int(r["original_wins"]) for r in chosen) == entry["recovered"]
        assert sum(not int(r["successful_source"]) for r in chosen) == entry["failed_source"]
        assert sum(int(r["wins"]) == cfg["group"] for r in chosen) == entry["uniform_wins"]
        assert entry["probes"] == (entry["slots"] - entry["rejected"]) * cfg["group"]
    print("Matched", sum(len(v) for v in rows.values()), "task-level selection records")
    return prep


def tables(root):
    summary = load(root / "summary.json")
    audit = load(root / "audit.json")
    assert audit["full"] and audit["token_check"]
    for name, key in [
        ("training", "training"),
        ("learning_curve", "curve"),
        ("test_by_seed", "test_by_seed"),
        ("success", "rates"),
    ]:
        same(root / f"{name}.csv", summary[key])
    scalar, paired = [], []
    for r in summary["contrasts"]:
        out = {k: v for k, v in r.items() if not isinstance(v, list)}
        for k in ["ci", "joint_ci", "seed_range", "leave_one"]:
            out[k + "_lo"], out[k + "_hi"] = r[k]
        scalar.append(out)
        for link in r["paired"]:
            paired.append({k: r[k] for k in ["model", "env", "population", "first", "second"]} | link)
    same(root / "contrasts.csv", scalar)
    same(root / "paired.csv", paired)
    same(root / "exposure.csv", load(root / "exposure.json"))
    trained = {run_key(r): r for r in summary["training"]}
    seen = set()
    for r in table(root / "adapter_index.csv"):
        k = run_key(r)
        assert k not in seen and k in trained
        seen.add(k)
        assert r["init_digest"] == trained[k]["initial_adapter"]
        assert r["state_digest"] == trained[k]["final_adapter"]
        assert int(r["trained_parameters"]) == trained[k]["trained_parameters"]
        assert int(r["bytes"]) >= int(r["trained_parameters"]) * 4
        assert len(r["config_sha256"]) == len(r["weights_sha256"]) == 64
    assert set(trained) == seen
    costs = list(table(root / "evaluation_costs.csv"))
    resources = load(root / "resources.json")
    assert len(costs) == resources["evaluations"] == len(audit["evaluation"])
    assert resources["episodes"] == sum(int(r["episodes"]) for r in costs)
    assert resources["evaluation_generated"] == sum(int(r["generated"]) for r in costs)
    assert resources["evaluation_actions"] == sum(int(r["actions"]) for r in costs)
    assert math.isclose(resources["evaluation_seconds"], sum(float(r["active_seconds"]) for r in costs))
    assert resources["generated"] == sum(r["generated"] for r in trained.values())
    reissued = load(root / "evaluation_replays.json")
    same(root / "evaluation_replays.csv", reissued["details"])
    assert resources["episodes"] == sum(r["episodes"] for r in reissued["details"]) == verify_reissues(root)
    print(
        "Verified exported tables for",
        len(trained),
        "training runs and",
        resources["episodes"],
        "evaluation episodes",
    )
    return summary


def verify(root):
    prep = preparation(root)
    primary = tables(root)
    assert all(v == primary[k] for k, v in prep.items())
    same(root / "families.csv", load(root / "families.json"))
    if (root / "deferral/summary.json").exists():
        tables(root / "deferral")
    if (root / "stability/summary.json").exists():
        repeat = load(root / "stability/summary.json")
        for table_name in ["partitions", "effects"]:
            same(root / f"stability/{table_name}.csv", repeat[table_name])
    if (root / "decoder_check.json").exists():
        d = load(root / "decoder_check.json")
        parts = d["details"]
        assert len(parts) == 12 and sum(x["input_rows"] for x in parts) == d["rows"]
        assert sum(x["actions"] for x in parts) == d["actions"]
        assert sum(x["all_tokens"]["tokens"] for x in parts) == d["tokens"]
        assert sum(x["all_tokens"]["top1_different"] for x in parts) == d["top1_different"]
        assert sum(x["first_tokens"]["top1_different"] for x in parts) == d["first_token_different"]
        assert math.isclose(1 - d["top1_different"] / d["tokens"], d["top1_agreement"])
        print("Verified numerical comparison for", d["tokens"], "logged action tokens")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--preparation", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for diagnostic checks")
    if args.preparation:
        preparation(args.results)
    else:
        verify(args.results)
