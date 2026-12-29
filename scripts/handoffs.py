"""Count which adopted positions actually offered a reward contrast during GRPO.

An observation unit is one frozen task position in one training seed. Include
positions never revisited. Do not equate solving from a prefix with a gradient.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations, groupby
from pathlib import Path

from scripts.reproduce import check_equal
from scripts.trace import visits
from scripts.verify_tables import same
from tgte.exposure import KEY, SELECTORS, classes, run_key, table
from tgte.io import load, save
from tgte.metrics import csv_file
from tgte.rollout import GROUP
from tgte.study import RUNS, protocol

EXAMPLE = (
    "train/pick_and_place_simple-CreditCard-None-CoffeeTable-217/trial_T20190909_135838_223609/game.tw-pddl"
)
EXAMPLE_RUN = ("8b", "alfworld", "reference", 20261228)
ACCESS = ("unvisited", "not_reached", "reached_no_win", "reached_win")


def new_row(trial, start):
    position = int(start["depth"])
    assert position > 0
    return dict(
        **dict(zip(KEY, trial, strict=True)),
        task_id=start["task_id"],
        selected_depth=position,
        probe_wins=int(start["wins"]),
        first_contrast=int(int(start["immediate_pairs"]) > 0),
        original_fail=int(int(start["original_wins"]) == 0),
        at_selected=0,
        signal_at_selected=0,
        immediate_at_selected=0,
        signal_first_visit=0,
        immediate_first_visit=0,
        flat_win_at_selected=0,
        flat_loss_at_selected=0,
        earlier=0,
        signal_earlier=0,
        origins_after_advance=0,
        advances=0,
        advances_to_origin=0,
        rollbacks=0,
        final_origin=0,
    )


def update(row, group):
    assert len(group) == GROUP and all(int(v["complete_group"]) for v in group)
    item = group[0]
    depth = int(item["start"])
    event = item["event"]
    assert depth <= row["selected_depth"] and all(v["task_id"] == row["task_id"] for v in group)
    if int(item["final"]):
        assert event == "final" and depth == 0
        row["final_origin"] += 1
        return
    signal = len({float(v["reward"]) for v in group}) > 1
    assert signal == any(float(v["advantage"]) != 0 for v in group)
    wins = sum(int(v["success"]) for v in group)
    if depth == row["selected_depth"]:
        row["at_selected"] += 1
        immediate = any(
            a["first_action_class"] != b["first_action_class"] and float(a["reward"]) != float(b["reward"])
            for a, b in combinations(group, 2)
        )
        if row["at_selected"] == 1:
            row["signal_first_visit"] = int(signal)
            row["immediate_first_visit"] = int(immediate)
        row["immediate_at_selected"] += int(immediate)
        if signal:
            row["signal_at_selected"] += 1
        elif wins == GROUP:
            row["flat_win_at_selected"] += 1
        else:
            assert wins == 0
            row["flat_loss_at_selected"] += 1
    else:
        row["earlier"] += 1
        row["signal_earlier"] += int(signal)
        row["origins_after_advance"] += int(depth == 0 and row["advances_to_origin"] > 0)
    if event == "advance":
        assert wins == GROUP and depth > 0 and int(item["after"]) == depth // 2
        row["advances"] += 1
        row["advances_to_origin"] += int(int(item["after"]) == 0)
    if event == "rollback":
        assert not signal and wins == 0 and depth < int(item["after"])
        row["rollbacks"] += 1


def baseline_access(ledger):
    """Look up natural access to the exact same history before the forced final phase."""
    data = defaultdict(Counter)
    for r in ledger:
        if r["arm"] != "baseline" or int(r["final"]) or not int(r["complete_group"]):
            continue
        assert int(r["start"]) == 0
        key = r["model"], r["env"], int(r["seed"]), r["task_id"]
        counts = data[key]
        counts["attempts"] += 1
        for arm in SELECTORS:
            if int(r[arm + "_hit"]):
                counts[arm + "_hits"] += 1
                counts[arm + "_wins"] += int(r["success"])
    return data


def access_summary(counts, arm):
    attempts, hits, wins = counts["attempts"], counts[arm + "_hits"], counts[arm + "_wins"]
    assert 0 <= wins <= hits <= attempts and attempts % GROUP == 0
    category = ACCESS[int(attempts > 0) + int(hits > 0) + int(wins > 0)]
    return dict(
        baseline_attempts=attempts, baseline_hits=hits, baseline_wins=wins, baseline_access=category
    )


def records(root):
    starts = list(table(root / "task_starts.csv"))
    for r in starts:
        if int(r["depth"]):
            rewards = [float(v) for v in r["rewards"].split("|")]
            assert len(rewards) == GROUP
            pairs = sum(a != b for a, b in combinations(rewards, 2))
            assert int(r["immediate_pairs"]) <= pairs == int(r["difference_pairs"])
            assert (pairs == 0) == (int(r["wins"]) == GROUP)
    baseline = baseline_access(table(root / "train_episodes.csv.gz"))
    raw = table(root / "train_episodes.csv.gz")
    for trial, rows in groupby(raw, key=run_key):
        if trial[2] not in SELECTORS:
            continue
        selected = {
            s["task_id"]: new_row(trial, s)
            for s in starts
            if (s["model"], s["env"], s["arm"]) == trial[:3] and int(s["depth"])
        }
        for _, group in groupby(rows, key=lambda x: (x["iteration"], x["group_in_batch"])):
            g = list(group)
            first = g[0]
            key = first["task_id"]
            if int(first["start"]) > 0:
                assert key in selected
            if key in selected and int(first["complete_group"]):
                update(selected[key], g)
        for task, row in selected.items():
            m, e, arm, seed = trial
            yield row | access_summary(baseline[m, e, seed, task], arm)


def counts(rows):
    x = Counter(positions=len(rows))
    for k in (
        "at_selected",
        "signal_at_selected",
        "immediate_at_selected",
        "signal_first_visit",
        "immediate_first_visit",
        "flat_win_at_selected",
        "flat_loss_at_selected",
        "earlier",
        "signal_earlier",
        "origins_after_advance",
        "advances",
        "advances_to_origin",
        "rollbacks",
        "final_origin",
    ):
        x[k + "_groups"] = sum(r[k] for r in rows)
        x[k + "_positions"] = sum(r[k] > 0 for r in rows)
    x["twice"] = sum(r["at_selected"] >= 2 for r in rows)
    x["only_flat_wins"] = sum(
        r["at_selected"] > 0 and r["flat_win_at_selected"] == r["at_selected"] for r in rows
    )
    x["signal_anywhere"] = sum(r["signal_at_selected"] + r["signal_earlier"] > 0 for r in rows)
    assert (
        x["at_selected_groups"]
        == x["signal_at_selected_groups"]
        + x["flat_win_at_selected_groups"]
        + x["flat_loss_at_selected_groups"]
    )
    assert x["advances_positions"] <= x["twice"] and x["rollbacks_positions"] <= x["advances_positions"]
    for tail in ("_groups", "_positions"):
        assert x["immediate_at_selected" + tail] <= x["signal_at_selected" + tail]
        assert x["immediate_first_visit" + tail] <= x["signal_first_visit" + tail]
        assert x["immediate_first_visit" + tail] <= x["immediate_at_selected" + tail]
    assert x["signal_first_visit_positions"] <= x["signal_at_selected_positions"]
    return dict(x)


def summarize(rows, training):
    cells = []
    for arm in SELECTORS:
        subset = [r for r in rows if r["arm"] == arm]
        stats = counts(subset)
        runs = [r for r in training if r["arm"] == arm]
        for col, key in [("advances_groups", "advance"), ("rollbacks_groups", "rollback")]:
            assert stats[col] == sum(r[key] for r in runs)
        for condition, fn in [
            ("all", lambda r: True),
            ("all_probes_win", lambda r: r["probe_wins"] == GROUP),
            ("mixed_probes", lambda r: 0 < r["probe_wins"] < GROUP),
            ("partial_only", lambda r: r["probe_wins"] == 0),
            ("first_contrast", lambda r: bool(r["first_contrast"])),
            ("same_first", lambda r: not r["first_contrast"] and r["probe_wins"] < GROUP),
            ("original_failure", lambda r: bool(r["original_fail"])),
        ]:
            cells.append(dict(arm=arm, condition=condition, **counts([r for r in subset if fn(r)])))
        for category in ACCESS:
            members = [r for r in subset if r["baseline_access"] == category]
            cells.append(dict(arm=arm, condition="baseline_" + category, **counts(members)))
    return cells


def example():
    model, env, arm, seed = EXAMPLE_RUN
    directory = RUNS / model / env / arm / f"seed-{seed}"
    path = load(directory.parent / "starts.json.gz")["starts"].get(EXAMPLE)
    if not path:
        return None
    data = []
    for v in visits(directory, EXAMPLE):
        d = v["start"]
        options = [t["steps"][d]["action"] for t in v["trajectories"]]
        data.append(
            dict(
                **{
                    k: v[k]
                    for k in (
                        "iteration",
                        "start",
                        "after",
                        "wins",
                        "event",
                        "rewards",
                        "advantages",
                        "final",
                    )
                },
                first_actions=options,
                last_observation=(path["steps"][d - 1]["state"]["obs"] if d else path["initial"]["obs"]),
            )
        )
    return dict(
        **dict(zip(KEY, EXAMPLE_RUN, strict=True)),
        task_id=EXAMPLE,
        goal=path["initial"]["obs"].splitlines()[-1],
        history=data,
    )


def validate_case(root, story):
    if not story:
        return
    key = run_key(story)
    matching = [
        r
        for r in table(root / "train_episodes.csv.gz")
        if r["arm"] == key[2]
        and r["task_id"] == story["task_id"]
        and run_key(r) == key
        and int(r["complete_group"])
    ]
    assert len(matching) == GROUP * len(story["history"])
    for i, rec in enumerate(story["history"]):
        group = matching[GROUP * i : GROUP * (i + 1)]
        assert all(
            int(r["iteration"]) == rec["iteration"]
            and int(r["start"]) == rec["start"]
            and int(r["after"]) == rec["after"]
            and r["event"] == rec["event"]
            for r in group
        )
        assert [float(r["reward"]) for r in group] == rec["rewards"]
        assert [float(r["advantage"]) for r in group] == rec["advantages"]
        assert [int(r["first_action_class"]) for r in group] == classes(rec["first_actions"])
        assert sum(int(r["success"]) for r in group) == rec["wins"]


def analyze(root, verify=False):
    runs = load(root / "summary.json")["training"]
    cfg = protocol()
    assert len(runs) == 54
    rows = list(records(root))
    n = sum(int(r["depth"]) > 0 for r in table(root / "task_starts.csv"))
    assert len(rows) == n * len(cfg["seeds"])
    cells = summarize(rows, runs)
    story = load(root / "course_example.json") if verify else example()
    validate_case(root, story)
    if verify:
        same(root / "handoff_visits.csv.gz", rows)
        same(root / "handoffs.csv", cells)
        check_equal(cells, load(root / "handoffs.json"), "handoffs")
    else:
        csv_file(root / "handoff_visits.csv.gz", rows)
        csv_file(root / "handoffs.csv", cells)
        save(root / "handoffs.json", cells)
        save(root / "course_example.json", story)
    print("Checked", len(rows), "adopted position and seed pairs across", len(cells), "subsets")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for diagnostic checks")
    analyze(args.results, args.verify)
