"""Descriptive metrics derived only from recorded simulation and training events."""

from __future__ import annotations

import csv
import gzip
import io
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from tgte.io import load
from tgte.rollout import GROUP, endpoint, finished, reward, success, tokens
from tgte.selection import groups_from
from tgte.statistics import ANALYSIS, compare, strata_for
from tgte.study import RUNS


def csv_file(path, rows):
    """Write a small UTF-8 spreadsheet or a reproducible compressed episode ledger."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = iter(rows)
    first = next(rows)
    with path.open("wb") as stream:
        buffer = (
            gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0)
            if path.suffix == ".gz"
            else stream
        )
        with io.TextIOWrapper(buffer, encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=first.keys())
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)


def preparation(size, env):
    folder = RUNS / size / env
    start = load(folder / "train/summary.json")
    grouped = groups_from(folder / "train")
    won = Counter(sum(map(success, g)) for g in grouped.values())
    item = dict(
        model=size,
        env=env,
        tasks=start["tasks"],
        initial_episodes=start["episodes"],
        initial_wins=start["successes"],
        initial_reward=start["mean_reward"],
        initial_tokens=start["tokens"],
        initial_actions=start["counts"]["new_actions"],
        initial_seconds=start["elapsed"],
        all_fail=won[0],
        all_success=won[4],
        mixed=sum(won[k] for k in (1, 2, 3)),
        flat_fail=sum(not any(map(success, g)) and len(set(map(reward, g))) == 1 for g in grouped.values()),
    )
    large = load(folder / "nominations/summary.json")
    for key in ("calls", "input_tokens", "output_tokens", "cached", "elapsed"):
        item["selector_" + key] = large[key]
    picks = []
    details = []
    for arm in ["self", "reference"]:
        stats = load(folder / arm / "selection.json")
        decisions = load(folder / arm / "evidence.json.gz")
        evidence = [ev for rec in decisions.values() for ev in rec["evidence"]]
        chosen = [rec["selected"] for rec in decisions.values() if rec["selected"]]
        source = Counter(c["reason"] for c in chosen)
        counts = stats["counts"]
        recovered = sum(rec["original_wins"] == 0 and bool(rec["selected"]) for rec in decisions.values())
        depths = [c["depth"] for c in chosen]
        active = sum(c["difference_pairs"] > 0 for c in chosen)
        picks.append(
            dict(
                model=size,
                env=env,
                arm=arm,
                slots=stats["slots"],
                rejected=stats["rejected"],
                probes=stats["probe_episodes"],
                probe_tokens=stats["probe_tokens"],
                probe_seconds=stats["elapsed"],
                probe_actions=counts["new_actions"],
                validation_actions=counts["validation_actions"],
                probe_replays=counts["replay_actions"],
                verified=sum(c["verified"] for c in evidence),
                useful=sum(c["useful"] for c in evidence),
                selected=stats["selected"],
                deferred=stats["deferred"],
                recovered=recovered,
                failed_source=stats["new_success"],
                immediate=stats["immediate"],
                active=active,
                uniform_wins=sum(c["wins"] == GROUP for c in chosen),
                partial_signal=sum(c["wins"] == 0 and c["difference_pairs"] > 0 for c in chosen),
                median_depth=median(depths) if depths else 0,
                mean_depth=mean(depths) if depths else 0,
                branches=source["branch"],
                win_mid=source["win_mid"],
                win_late=source["win_late"],
                loss_mid=source["loss_mid"],
                loss_late=source["loss_late"],
            )
        )
        for key, d in decisions.items():
            c = d["selected"] or {}
            details.append(
                dict(
                    model=size,
                    env=env,
                    arm=arm,
                    task_id=key,
                    family=d["task"]["family"],
                    original_wins=d["original_wins"],
                    original_rewards="|".join(map(str, d["initial_rewards"])),
                    quota=len(d["evidence"]),
                    rejected=sum("rejected" in e for e in d["evidence"]),
                    verified=sum(e["verified"] for e in d["evidence"]),
                    deferred=int(d["deferred"]),
                    label=c.get("position", ""),
                    reason=c.get("reason", "origin"),
                    depth=c.get("depth", 0),
                    successful_source=int(c.get("witness", False)),
                    wins=c.get("wins", ""),
                    immediate_pairs=c.get("immediate_pairs", ""),
                    difference_pairs=c.get("difference_pairs", ""),
                    rewards="|".join(map(str, c.get("rewards", []))),
                )
            )
    return item, picks, details


def waypoint(env, step):
    """A conservative observable marker just before a follow-up decision."""
    obs = step["state"]["obs"]
    if env == "alfworld":
        return step["action"].startswith("take ") and obs.startswith("You pick up ")
    if env == "sciworld":
        return " is now connected to " in obs
    if env == "webshop":
        return step["action"].startswith("search[") and "Page 1 (Total results:" in obs
    raise KeyError(env)


def opportunity(row):
    """Count at most once per episode. The decision must be a new action."""
    steps = row["steps"]
    for i in range(max(1, row["start"]), len(steps)):
        if waypoint(row["task"]["env"], steps[i - 1]):
            return True
    return False


def training(size, env, arm, seed):
    folder = RUNS / size / env / arm / f"seed-{seed}"
    info = load(folder / "complete.json")
    fields = [
        "model",
        "env",
        "arm",
        "seed",
        "budget",
        "generated",
        "full_group_tokens",
        "groups",
        "active_groups",
        "updates",
        "continued_groups",
        "final_groups",
        "iteration",
        "elapsed",
        "trained_parameters",
        "peak_gb",
        "initial_adapter",
        "final_adapter",
    ]
    report = {k: info[k] for k in fields}
    for key in ("advance", "rollback", "invalid_replay", "incomplete"):
        report[key] = info["events"].get(key, 0)
    report.update(
        replay_actions=info["counts"]["replay_actions"],
        new_actions=info["counts"]["new_actions"],
        resets=info["counts"]["resets"],
        dropped_tokens=info["generated"] - info["full_group_tokens"],
    )
    seen = Counter()
    bins = [Counter() for _ in range(10)]
    metrics = Counter()
    for i in range(info["iteration"]):
        batch = load(folder / f"episodes/{i:05}.json.gz")
        stats = batch["stats"]
        traces = batch["traces"]
        stage = Counter(
            generated=batch["token_end"] - batch["token_start"],
            rollout_s=batch["rollout_seconds"],
            update_s=stats["update_seconds"],
            groups=len(batch["groups"]),
            active_groups=stats["active_groups"],
            signal_tokens=stats.get("signal_tokens", 0),
            prompt_tokens=sum(stats.get("prompt_tokens", [])),
            observation_tokens=sum(stats.get("observation_tokens", [])),
        )
        group_index = 0
        for j in range(0, len(traces), GROUP):
            group = traces[j : j + GROUP]
            if not all(map(finished, group)):
                continue
            record = batch["groups"][group_index]
            group_index += 1
            seen[record["key"]] += 1
            d = record["start"]
            active = len(set(record["rewards"])) > 1
            stage["continued_groups"] += int(d > 0)
            stage["active_prefix_groups"] += int(d > 0 and active)
            stage["all_win_groups"] += int(record["wins"] == GROUP)
            stage["flat_failure_groups"] += int(record["wins"] == 0 and not active)
            stage["partial_signal_groups"] += int(record["wins"] == 0 and active)
            stage["wins"] += record["wins"]
            stage["score_sum"] += sum(record["rewards"])
            if batch["final"]:
                stage["final_wins"] += record["wins"]
                stage["final_tokens"] += sum(map(tokens, group))
                stage["final_groups"] += 1
            for k, t in enumerate(group):
                if opportunity(t):
                    stage["opportunities"] += 1
                    stage["opportunities_with_signal"] += int(
                        stats["advantages"][(group_index - 1) * GROUP + k] != 0
                    )
                    stage["opportunities_from_prefix"] += int(d > 0)
            stage["sum_depth"] += d
        assert group_index == len(batch["groups"])
        metrics.update(stage)
        bins[min(9, batch["token_start"] * 10 // info["budget"])].update(stage)
    for k in ["groups", "generated", "active_groups", "continued_groups", "final_groups"]:
        assert metrics[k] == report[k]
    report["tasks_visited"] = len(seen)
    report["mean_visits"] = info["groups"] / len(seen)
    report["train_success"] = metrics["wins"] / (info["groups"] * GROUP)
    report["final_train_success"] = metrics["final_wins"] / (info["final_groups"] * GROUP)
    report["active_share"] = info["active_groups"] / info["groups"]
    report["mean_prefix_depth"] = metrics["sum_depth"] / max(1, info["continued_groups"])
    report["prefix_share"] = info["continued_groups"] / info["groups"]
    for k in (
        "signal_tokens",
        "active_prefix_groups",
        "flat_failure_groups",
        "partial_signal_groups",
        "opportunities",
        "opportunities_with_signal",
        "opportunities_from_prefix",
        "all_win_groups",
        "prompt_tokens",
        "observation_tokens",
        "update_s",
        "rollout_s",
        "final_tokens",
    ):
        report[k] = metrics[k]
    for k in ("active_groups", "groups", "opportunities", "opportunities_with_signal"):
        report[k + "_per_100k"] = report[k] * 1e5 / info["generated"]
    report["signal_token_share"] = metrics["signal_tokens"] / info["generated"]
    timeline = [
        dict(
            model=size,
            env=env,
            arm=arm,
            seed=seed,
            decile=j + 1,
            **{
                k: c[k]
                for k in (
                    "generated",
                    "groups",
                    "continued_groups",
                    "active_groups",
                    "signal_tokens",
                    "wins",
                    "score_sum",
                    "opportunities",
                    "opportunities_with_signal",
                    "partial_signal_groups",
                )
            },
        )
        for j, c in enumerate(bins)
    ]
    return report, timeline


def evaluations(size, env, arm, seed, parts):
    folder = RUNS / size / env
    if arm != "base":
        folder = folder / arm / f"seed-{seed}"
    for part in parts:
        for path in sorted((folder / part).glob("*.json.gz")):
            for t in load(path):
                assert t["start"] == 0 and t["task"]["split"] == part
                yield dict(
                    model=size,
                    env=env,
                    arm=arm,
                    seed=seed,
                    part=part,
                    task_id=t["task"]["id"],
                    family=t["task"]["family"],
                    stratum=strata_for([t["task"]])[0],
                    success=int(success(t)),
                    reward=reward(t),
                    actions=len(t["steps"]),
                    tokens=tokens(t),
                    at_limit=int(not endpoint(t)["done"]),
                    opportunity=int(opportunity(t)),
                )


def evaluate_cell(plan, size, env, population, source=evaluations, contrasts=None):
    """Complete paired outcomes. Use the original 240 only once when expanding."""
    parts = ["test", "extended"] if population == "full" else ["test"]
    rates = []
    matrices = {}
    ids = []
    labels = []
    for arm in ["base", *plan["arms"]]:
        matrices[arm] = []
        seeds = [None] if arm == "base" else plan["seeds"]
        for seed in seeds:
            outcomes = list(source(size, env, arm, seed, parts))
            assert outcomes
            current = [r["task_id"] for r in outcomes]
            if not ids:
                ids = current
                labels = [r["stratum"] for r in outcomes]
                assert len(ids) == len(set(ids))
            assert ids == current
            values = np.array([r["success"] for r in outcomes], dtype=np.float64)
            matrices[arm].append(values)
            families = sorted({r["family"] for r in outcomes})
            by_family = [mean(r["success"] for r in outcomes if r["family"] == f) for f in families]
            rates.append(
                dict(
                    model=size,
                    env=env,
                    population=population,
                    arm=arm,
                    seed=seed,
                    n=len(ids),
                    wins=int(values.sum()),
                    success=float(values.mean()),
                    family_balanced_success=mean(by_family),
                    mean_reward=mean(r["reward"] for r in outcomes),
                    mean_actions=mean(r["actions"] for r in outcomes),
                    at_limit=sum(r["at_limit"] for r in outcomes),
                    tokens=sum(r["tokens"] for r in outcomes),
                    opportunities=sum(r["opportunity"] for r in outcomes),
                )
            )
    aggregates = []
    for arm in ["base", *plan["arms"]]:
        runs = [r for r in rates if r["arm"] == arm]
        vals = [r["success"] for r in runs]
        aggregates.append(
            dict(
                model=size,
                env=env,
                population=population,
                arm=arm,
                seeds=len(runs),
                n=len(ids),
                wins=sum(r["wins"] for r in runs),
                trials=len(runs) * len(ids),
                success=mean(vals),
                seed_sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                low=min(vals),
                high=max(vals),
                mean_reward=mean(r["mean_reward"] for r in runs),
                family_balanced_success=mean(r["family_balanced_success"] for r in runs),
            )
        )
    differences = []
    pairs = [ANALYSIS["primary"], *ANALYSIS["secondary"]] if contrasts is None else contrasts
    for left, right in pairs:
        stat, task, joint = compare(matrices[left], matrices[right], labels, env + "/" + population)
        stat.update(model=size, env=env, population=population, first=left, second=right)
        for seed, row in zip(plan["seeds"], stat["paired"], strict=True):
            row["seed"] = seed
        differences.append((stat, task, joint))
    return rates, aggregates, differences
