"""Post hoc ALFWorld failure locations from the original held-out transcripts.

Only acknowledgment messages sent by the simulator count. This code never
runs in a policy process and never infers success from command text.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from scripts.verify_tables import same
from tgte.exposure import table
from tgte.io import load
from tgte.metrics import csv_file
from tgte.rollout import success
from tgte.splits import tasks
from tgte.study import RUNS, protocol

TOOLS = {
    "pick_clean_then_place_in_recep": "clean",
    "pick_cool_then_place_in_recep": "cool",
    "pick_heat_then_place_in_recep": "heat",
}
PICK = "pick up"
VERBS = (PICK, *TOOLS.values())
CONFIRMATION = re.compile(r"You (pick up|clean|cool|heat) the (\w+) (\d+) (from|using) the (\w+) (\d+)\.")
LABELS = ("no_pickup", "no_tool", "after_tool", "other_incomplete", "success")


def object_type(task_id):
    family, target, *_ = task_id.split("/")[1].split("-")
    return family, target.lower()


def confirmations(trace):
    events = []
    for step, rec in enumerate(trace["steps"], 1):
        text = rec["state"]["obs"]
        if text.startswith(tuple(f"You {v} the " for v in VERBS)):
            assert CONFIRMATION.fullmatch(text), text
            events.append([step, text])
    return events


def classify(task_id, actions, solved, events):
    family, target = object_type(task_id)
    operation = TOOLS.get(family, "")
    pickup = {}
    use = 0
    last = 0
    for step, text in events:
        assert last < step <= actions
        last = step
        m = CONFIRMATION.fullmatch(text)
        assert m and (m[1] == PICK) == (m[4] == "from")
        if m[2] != target:
            continue
        if m[1] == PICK:
            pickup.setdefault(m[3], step)
        elif m[1] == operation:
            assert m[3] in pickup, "The treated object instance must have been picked up"
            use = use or step
    if solved:
        assert pickup and (not operation or use)
        outcome = "success"
    elif not pickup:
        outcome = "no_pickup"
    elif not operation:
        outcome = "other_incomplete"
    else:
        outcome = "after_tool" if use else "no_tool"
    return dict(
        target=target,
        operation=operation,
        first_pickup=min(pickup.values(), default=0),
        first_tool_use=use,
        outcome=outcome,
    )


def raw_events(root):
    """Extract evidence only for held-out rows. Cross-check IDs and native scores."""
    part = "test"
    known = tasks("alfworld", part)
    for model, arm, seed in policies(root):
        folder = RUNS / model / "alfworld"
        if arm != "base":
            folder = folder / arm / f"seed-{seed}"
        traces = (t for f in sorted((folder / part).glob("*.json.gz")) for t in load(f))
        for trace, task in zip(traces, known, strict=True):
            assert trace["task"] == task and trace["start"] == 0
            yield dict(
                model=model,
                arm=arm,
                seed=seed,
                task_id=task["id"],
                actions=len(trace["steps"]),
                success=int(success(trace)),
                confirmations=json.dumps(confirmations(trace), separators=(",", ":")),
            )


def policies(root):
    plan = protocol()
    extra = root.name == "deferral"
    seeds = load(root / "summary.json")["seeds"] if extra else plan["seeds"]
    for model in plan["models"]:
        if not extra:
            yield model, "base", ""
        for arm in ["deferred"] if extra else plan["arms"]:
            for seed in seeds:
                yield model, arm, str(seed)


def classify_rows(root, events):
    fields = ("model", "arm", "seed", "task_id")
    wanted = {(*p, t["id"]) for p in policies(root) for t in tasks("alfworld", "test")}
    scores = {}
    for row in table(root / "test_episodes.csv.gz"):
        if row["env"] == "alfworld":
            key = tuple(row[k] for k in fields)
            assert row["part"] == "test" and key in wanted and key not in scores
            assert object_type(row["task_id"])[0] == row["family"]
            scores[key] = int(row["actions"]), int(row["success"])
    assert set(scores) == wanted
    for event in events:
        key = tuple(event[k] for k in fields)
        actions, solved = scores.pop(key)
        assert actions == int(event["actions"]) and solved == int(event["success"])
        state = classify(key[-1], actions, solved, json.loads(event["confirmations"]))
        yield dict(event, **state)
    assert not scores


def summarize(rows):
    counts = {}
    for row in rows:
        for scope in ("all", "tool" if row["operation"] else "other"):
            totals = counts.setdefault((row["model"], row["arm"], scope), Counter())
            totals[row["outcome"]] += 1
    for (model, arm, scope), c in counts.items():
        assert set(c) <= set(LABELS)
        assert scope != "other" or (c["no_tool"] + c["after_tool"] == 0)
        assert scope != "tool" or not c["other_incomplete"]
        yield dict(model=model, arm=arm, scope=scope, n=sum(c.values()), **{k: c[k] for k in LABELS})


def discordant(rows):
    """Pool within-seed disagreements only, keeping the losing run's failure category."""
    data = {(r["model"], r["arm"], r["seed"], r["task_id"]): r["outcome"] for r in rows}
    assert len(data) == len(rows)
    for model in protocol()["models"]:
        for winner, loser in (("baseline", "self"), ("self", "baseline")):
            c = Counter()
            for (m, arm, seed, task), value in data.items():
                if m != model or arm != winner or value != "success":
                    continue
                reason = data[m, loser, seed, task]
                if reason != "success":
                    c[reason] += 1
            yield dict(
                model=model,
                winner=winner,
                loser=loser,
                n=sum(c.values()),
                **{k: c[k] for k in LABELS if k != "success"},
            )


def report(root, verify, raw=False):
    archive = root / "alf_events.csv.gz"
    summary = root / "alf_outcomes.csv"
    if verify:
        rows = list(classify_rows(root, table(archive)))
        same(archive, rows)
        if raw:
            same(archive, classify_rows(root, raw_events(root)))
    else:
        rows = list(classify_rows(root, raw_events(root)))
        csv_file(archive, rows)
    output = same if verify else csv_file
    output(summary, summarize(rows))
    if root.name != "deferral":
        output(root / "alf_discordant.csv", discordant(rows))
    print("ALFWorld", root, len(rows), "held-out results classified by confirmed object and tool use")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--raw", action="store_true", help="Also compare to every native observation in runs/"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for diagnostic checks")
    report(args.results, args.verify, args.raw)
    if (args.results / "deferral/summary.json").exists():
        report(args.results / "deferral", args.verify, args.raw)
