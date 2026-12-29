"""Cross-check compact training tables on an ordinary CPU, with no simulator."""

from __future__ import annotations

import math
from collections import Counter
from itertools import groupby
from statistics import mean, stdev

from tgte.exposure import classes, run_key, table
from tgte.io import seed_for
from tgte.rollout import GROUP
from tgte.splits import tasks
from tgte.study import training_config


def verify_training(directory, summary, plan):
    runs = {run_key(r): r for r in summary["training"]}
    updates = iter(table(directory / "updates.csv.gz"))
    episodes = table(directory / "train_episodes.csv.gz")
    all_episodes = 0
    seen = set()
    for key, rows in groupby(episodes, key=run_key):
        assert key in runs and key not in seen, key
        seen.add(key)
        info = runs[key]
        model, env, arm, seed = key
        cfg = training_config(plan, *key)
        ids = {x["id"] for x in tasks(env, "train")}
        counts = Counter()
        visited = set()
        for iteration, (i, traces) in enumerate(groupby(rows, key=lambda x: int(x["iteration"]))):
            step = next(updates)
            assert run_key(step) == key and int(step["iteration"]) == i == iteration
            assert int(step["token_start"]) == counts["generated"]
            assert int(step["policy_seed"]) == seed_for(seed, model, env, "update", i)
            final = counts["generated"] >= cfg["budget"] * (1 - cfg["last_fraction"])
            assert int(step["final"]) == int(final)
            batch = Counter(iteration=1)
            entries = list(traces)
            assert 0 < len(entries) <= cfg["batch"] and not len(entries) % GROUP
            all_episodes += len(entries)
            unique = set()
            for j in range(0, len(entries), GROUP):
                group = entries[j : j + GROUP]
                shape = ("task_id", "start", "after", "event", "complete_group", "final")
                assert all(len({x[k] for x in group}) == 1 for k in shape)
                first = group[0]
                task = first["task_id"]
                assert task in ids and task not in unique
                unique.add(task)
                full = all(int(r["finished"]) for r in group)
                depth = int(first["start"])
                assert not (depth and (final or arm in ("baseline", "deferred")))
                assert int(first["complete_group"]) == int(full) and int(first["final"]) == int(final)
                for k, row in enumerate(group):
                    assert int(row["member"]) == k and int(row["group_in_batch"]) == j // GROUP
                    batch["generated"] += int(row["generated"])
                    batch["new_actions"] += int(row["new_actions"])
                    batch["prefix_cost"] += depth
                if not full:
                    assert int(step["token_end"]) == cfg["budget"] and first["event"] == "incomplete"
                    assert not any(r["first_action_class"] for r in group)
                    assert not any(
                        r["advantage"] or r["self_hit"] == "1" or r["reference_hit"] == "1" for r in group
                    )
                    batch["incomplete"] += 1
                    continue
                visited.add(task)
                labels = [int(r["first_action_class"]) for r in group]
                assert labels == classes(labels)
                scores = [float(r["reward"]) for r in group]
                mu, scale = mean(scores), stdev(scores) + 0.0001
                wins = sum(int(r["success"]) for r in group)
                signal = len(set(scores)) > 1
                batch["active_groups"] += int(signal)
                batch["active_prefix_groups"] += int(signal and depth > 0)
                batch["all_win_groups"] += int(wins == GROUP)
                batch["partial_signal_groups"] += int(wins == 0 and signal)
                batch["flat_failure_groups"] += int(wins == 0 and not signal)
                batch["continued_groups"] += int(depth > 0)
                batch["final_groups"] += int(final)
                batch["groups"] += 1
                batch["wins"] += wins
                if first["event"] in ("advance", "rollback"):
                    batch[first["event"]] += 1
                if final:
                    batch["final_wins"] += wins
                for r, score in zip(group, scores, strict=True):
                    weight = float(r["advantage"])
                    assert math.isclose(weight, (score - mu) / scale, abs_tol=0.0005, rel_tol=0.0002)
                    assert not int(r["partial_tokens"]) and int(r["new_actions"]) > 0
                    effective = weight != 0
                    cost = int(r["generated"])
                    marker = int(r["opportunity"])
                    batch["full_group_tokens"] += cost
                    batch["signal_tokens"] += cost * int(effective)
                    batch["prompt_tokens"] += int(r["prompt_tokens"])
                    batch["observation_tokens"] += int(r["observation_tokens"])
                    batch["opportunities"] += marker
                    batch["opportunities_with_signal"] += marker * int(effective)
                    batch["opportunities_from_prefix"] += marker * int(depth > 0)
                    batch["final_tokens"] += cost * int(final)
            for k in (
                "active_groups",
                "groups",
                "signal_tokens",
                "full_group_tokens",
                "new_actions",
                "incomplete",
            ):
                assert int(step[k]) == batch[k], (key, i, k)
            assert int(step["updated"]) == int(batch["active_groups"] > 0)
            assert int(step["advances"]) == batch["advance"] and int(step["rollbacks"]) == batch["rollback"]
            assert int(step["replay_actions"]) >= batch["prefix_cost"]
            assert 0 <= int(step["last_slot_rebuilds"]) <= int(step["batch_splits"]) + 1
            batch["updates"] = int(step["updated"])
            for k in ("replay_actions", "invalid_replay", "resets"):
                batch[k] = int(step[k])
            counts.update(batch)
            assert int(step["token_end"]) == counts["generated"] <= cfg["budget"]
        assert counts["generated"] == cfg["budget"] and len(visited) == info["tasks_visited"]
        fields = (
            "generated groups full_group_tokens active_groups updates continued_groups final_groups iteration "
            "advance rollback invalid_replay incomplete replay_actions new_actions resets signal_tokens "
            "active_prefix_groups flat_failure_groups partial_signal_groups opportunities opportunities_with_signal "
            "opportunities_from_prefix all_win_groups prompt_tokens observation_tokens final_tokens"
        ).split()
        for k in fields:
            assert info[k] == counts[k], (key, k, info[k], counts[k])
        assert math.isclose(counts["wins"] / (counts["groups"] * GROUP), info["train_success"])
        assert math.isclose(
            counts["final_wins"] / (counts["final_groups"] * GROUP), info["final_train_success"]
        )
    assert seen == runs.keys() and next(updates, None) is None
    return all_episodes
