"""Portable training ledgers and exact encounters at fixed training-only decisions."""

from __future__ import annotations

import csv
import gzip
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from tgte.io import load
from tgte.metrics import opportunity
from tgte.rollout import GROUP, finished, reward, success, tokens

KEY = ("model", "env", "arm", "seed")
SELECTORS = ("self", "reference")
COHORTS = ("all", "immediate", "recovered")
PHASES = ("all", "curriculum", "final")


def encountered(trace, target):
    """Match the visible prefix and require a subsequent *new* environment action."""
    if target is None:
        return False
    d = target["start"]
    if trace["task"] != target["task"] or not trace["start"] <= d < len(trace["steps"]):
        return False
    if trace["initial"]["obs"] != target["initial"]["obs"] or len(target["steps"]) != d:
        return False
    return all(
        a["action"] == b["action"] and a["state"]["obs"] == b["state"]["obs"]
        for a, b in zip(trace["steps"][:d], target["steps"], strict=True)
    )


def classes(actions):
    """Preserve command equality within the group, without copying free text."""
    seen = {}
    return [seen.setdefault(action, len(seen)) for action in actions]


def unpack_batch(batch, identifiers, targets):
    """Yield every charged trajectory, retaining incomplete groups as such."""
    stats = batch["stats"]
    rows = batch["traces"]
    assert len(rows) % GROUP == 0
    position = 0
    for j in range(0, len(rows), GROUP):
        group = rows[j : j + GROUP]
        complete = all(map(finished, group))
        meta = batch["groups"][position] if complete else None
        first = classes(t["steps"][t["start"]]["action"] for t in group) if complete else None
        for member, trace in enumerate(group):
            task = trace["task"]["id"]
            pos = GROUP * position + member
            if complete:
                assert meta["key"] == task and meta["start"] == trace["start"]
                assert reward(trace) == meta["rewards"][member]
            row = dict(
                **identifiers,
                iteration=batch["iteration"],
                group_in_batch=j // GROUP,
                member=member,
                task_id=task,
                final=int(batch["final"]),
                start=trace["start"],
                after=meta["after"] if complete else None,
                event=meta["event"] if complete else "incomplete",
                complete_group=int(complete),
                finished=int(finished(trace)),
                new_actions=len(trace["steps"]) - trace["start"],
                first_action_class=first[member] if complete else None,
                generated=tokens(trace),
                partial_tokens=len(trace.get("partial", [])),
                reward=reward(trace) if finished(trace) else None,
                success=int(success(trace)) if finished(trace) else None,
                advantage=stats["advantages"][pos] if complete else None,
                prompt_tokens=stats["prompt_tokens"][pos] if complete else None,
                observation_tokens=stats["observation_tokens"][pos] if complete else None,
                opportunity=int(complete and opportunity(trace)),
            )
            for selector in SELECTORS:
                row[selector + "_hit"] = int(complete and encountered(trace, targets[selector].get(task)))
            yield row
        position += int(complete)
    assert position == len(batch["groups"])


def episode_ledger(root, runs):
    targets = {}
    for trial in runs:
        cell = root / trial["model"] / trial["env"]
        if cell not in targets:
            targets[cell] = {s: load(cell / s / "starts.json.gz")["starts"] for s in SELECTORS}
        path = cell / trial["arm"] / ("seed-" + str(trial["seed"]))
        identifiers = {k: trial[k] for k in KEY}
        for i in range(trial["iteration"]):
            batch = load(path / f"episodes/{i:05}.json.gz")
            yield from unpack_batch(batch, identifiers, targets[cell])


def update_ledger(root, runs):
    for trial in runs:
        identifiers = {k: trial[k] for k in KEY}
        path = root / trial["model"] / trial["env"] / trial["arm"] / ("seed-" + str(trial["seed"]))
        for i in range(trial["iteration"]):
            step = load(path / f"steps/{i:05}.json")
            stats = step["stats"]
            yield dict(
                **identifiers,
                iteration=i,
                policy_seed=step["policy_seed"],
                token_start=step["token_start"],
                token_end=step["token_end"],
                final=int(step["final"]),
                groups=len(step["groups"]),
                active_groups=stats["active_groups"],
                updated=int(stats["updated"]),
                full_group_tokens=stats["masked_actions"],
                signal_tokens=stats.get("signal_tokens", 0),
                gradient_norm=stats["gradient_norm"],
                lr=stats.get("lr"),
                microbatches=stats.get("microbatches", 0),
                new_actions=step["counts"]["new_actions"],
                replay_actions=step["counts"]["replay_actions"],
                resets=step["counts"]["resets"],
                batch_splits=step["counts"].get("batch_splits", 0),
                last_slot_rebuilds=step["counts"].get("last_slot_rebuilds", 0),
                rollbacks=step["events"].get("rollback", 0),
                advances=step["events"].get("advance", 0),
                invalid_replay=step["events"].get("invalid_replay", 0),
                incomplete=step["events"].get("incomplete", 0),
                rollout_s=step["rollout_seconds"],
                update_s=stats["update_seconds"],
            )


def table(path):
    reader = gzip.open if Path(path).suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8-sig", newline="") as src:
        yield from csv.DictReader(src)


def cohorts(path):
    """Use only the frozen pre-training list to define position populations."""
    result = defaultdict(lambda: {s: {k: set() for k in COHORTS} for s in SELECTORS})
    for row in table(path):
        targets = result[row["model"], row["env"]][row["arm"]]
        if not int(row["depth"]):
            continue
        key = row["task_id"]
        targets["all"].add(key)
        if int(row["immediate_pairs"]):
            targets["immediate"].add(key)
        if not int(row["original_wins"]):
            assert int(row["wins"]) > 0
            targets["recovered"].add(key)
    return dict(result)


def run_key(row):
    return row["model"], row["env"], row["arm"], int(row["seed"])


def exposure_summary(directory, *, starts=None):
    targets = cohorts(starts or directory / "task_starts.csv")
    ledger = table(directory / "train_episodes.csv.gz")
    seen = set()
    for key, rows in groupby(ledger, key=run_key):
        assert key not in seen
        seen.add(key)
        yield from summarize_encounters(key, rows, targets[key[:2]])


def summarize_encounters(key, rows, cell):
    phase_cost = Counter()
    measures = defaultdict(Counter)
    touched = defaultdict(set)
    reached = defaultdict(set)
    for row in rows:
        mode = "final" if int(row["final"]) else "curriculum"
        item = row["task_id"]
        full = int(row["complete_group"])
        nonzero = bool(full and float(row["advantage"]) != 0.0)
        prefix = int(row["start"]) > 0
        for p in ("all", mode):
            phase_cost[p] += int(row["generated"])
            if not full:
                continue
            for selector in SELECTORS:
                hit = int(row[selector + "_hit"])
                if hit:
                    assert item in cell[selector]["all"]
                for cohort, pool in cell[selector].items():
                    if item not in pool:
                        continue
                    idx = p, selector, cohort
                    current = measures[idx]
                    touched[idx].add(item)
                    current["visits"] += 1
                    if hit:
                        reached[idx].add(item)
                        current["encounters"] += 1
                        current["with_signal"] += int(nonzero)
                        current["from_origin"] += int(not prefix)
                        current["wins"] += int(row["success"])
    for phase in PHASES:
        cost = phase_cost[phase]
        assert cost
        for selector in SELECTORS:
            for cohort, pool in cell[selector].items():
                idx = phase, selector, cohort
                c = measures[idx]
                assert c["with_signal"] <= c["encounters"] <= c["visits"]
                assert c["visits"] % GROUP == 0
                yield dict(
                    **dict(zip(KEY, key, strict=True)),
                    target_selector=selector,
                    cohort=cohort,
                    phase=phase,
                    target_tasks=len(pool),
                    visited_tasks=len(touched[idx]),
                    reached_tasks=len(reached[idx]),
                    generated=cost,
                    visits=c["visits"],
                    encounters=c["encounters"],
                    with_signal=c["with_signal"],
                    from_origin=c["from_origin"],
                    wins=c["wins"],
                    encounters_per_100k=c["encounters"] * 100000 / cost,
                    with_signal_per_100k=c["with_signal"] * 100000 / cost,
                )
