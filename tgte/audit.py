"""Read-only checks on stored episodes, selected prefixes and TRL updates."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from tgte.curriculum import Schedule, Stage
from tgte.identity import file_hash, object_hash, sample_identity, saved_adapter
from tgte.io import load, seed_for
from tgte.reference import prompts_for, requests_for
from tgte.rollout import (
    GROUP,
    MAX_ACTION,
    TEMPERATURE,
    Chat,
    action_text,
    finished,
    prefix,
    reward,
    success,
    tokens,
)
from tgte.selection import assess, choose, groups_from, nominate, propose
from tgte.splits import ROOT, SEED, tasks
from tgte.study import RUNS, training_config


def verify_splits():
    """Disjoint by instance, with WebShop target and instruction guards."""
    data = {}
    for env in ["alfworld", "sciworld", "webshop"]:
        split = {k: tasks(env, k) for k in ("train", "dev", "test")}
        seen = set()
        for part, rows in split.items():
            for r in rows:
                assert r["id"] not in seen and r["split"] == part and r["env"] == env
                seen.add(r["id"])
        if env == "webshop":
            goals = load(ROOT / "data/webshop/goals.json")
            keys = set()
            texts = set()
            for part in ("test", "dev", "train"):
                for r in split[part]:
                    g = goals[int(r["id"])]
                    text = (
                        g["instruction_text"]
                        .split(", and price lower than")[0]
                        .casefold()
                        .strip()
                        .rstrip(".")
                    )
                    if part != "test":
                        assert g["asin"] not in keys and text not in texts
                    keys.add(g["asin"])
                    texts.add(text)
        if env == "alfworld":

            def rooms(part):
                return {t["id"].split("/")[1].split("-")[-1] for t in split[part]}

            assert rooms("train").isdisjoint(rooms("test"))
        if env == "sciworld":
            assert all(len({t["family"] for t in rows}) == 30 for rows in split.values())
            extra = tasks(env, "extended")
            ids = {t["id"] for t in extra}
            assert len(ids) == len(extra) == 1579 and ids.isdisjoint(seen)
            assert all(t["split"] == "extended" and t["env"] == env for t in extra)
            split["extended"] = extra
        data[env] = {part: len(rows) for part, rows in split.items()}
    return data


@lru_cache(maxsize=3)
def tokenizer(size):
    from transformers import AutoTokenizer

    from tgte.hub import model_path

    return AutoTokenizer.from_pretrained(model_path(size), local_files_only=True, padding_side="left")


@lru_cache(maxsize=256000)
def decode_action(size, ids):
    return action_text(tokenizer(size).decode(ids, skip_special_tokens=True))


def check_episode(t, size, complete=True, decode=True):
    env = t["task"]["env"]
    assert 0 <= t["start"] <= len(t["steps"]) <= t["task"]["limit"]
    if complete:
        assert finished(t) and t["start"] < len(t["steps"]) and not t.get("partial")
    assert set(t).issubset({"initial", "task", "start", "steps", "partial"})
    assert t["initial"]["obs"] and not t["initial"]["done"]
    for i, step in enumerate(t["steps"], 1):
        ids = step["ids"]
        assert 0 < len(ids) <= MAX_ACTION[env]
        if decode:
            assert step["action"] == decode_action(size, tuple(ids))
            assert len(ids) == MAX_ACTION[env] or ids[-1] in (
                tokenizer(size).eos_token_id,
                tokenizer(size).pad_token_id,
            )
        state = step["state"]
        assert not state["done"] or i == len(t["steps"])
        assert state["success"] == (state["reward"] == 1 and state["done"])
        assert -1 <= state["reward"] <= 1 and math.isfinite(state["reward"])
        if env == "sciworld":
            assert state["reward"] == state["progress"][1] / 100
    if t.get("partial"):
        assert not finished(t) and len(t["partial"]) < MAX_ACTION[env]


def audit_initial(folder, size, env, decode=True):
    meta = load(folder / "train/summary.json")
    grouped = groups_from(folder / "train")
    assert meta["model"] == size and meta["env"] == env and meta["seed"] == SEED
    assert meta["temperature"] == TEMPERATURE and meta["tasks"] == len(tasks(env, "train"))
    rows = [t for g in grouped.values() for t in g]
    for row in rows:
        check_episode(row, size, decode=decode)
    assert sum(map(success, rows)) == meta["successes"]
    assert sum(len(t["steps"]) for t in rows) == meta["counts"]["new_actions"]
    assert meta["counts"]["generated"] == meta["tokens"]
    assert meta["counts"]["resets"] == len(rows) and not meta["counts"]["replay_actions"]
    assert math.isclose(sum(map(reward, rows)) / len(rows), meta["mean_reward"], abs_tol=1e-10)
    wins = Counter(sum(map(success, g)) for g in grouped.values())
    info = dict(
        tasks=len(grouped),
        episodes=len(rows),
        mixed=sum(wins[k] for k in (1, 2, 3)),
        all_won=wins[4],
        all_lost=wins[0],
        tokens=meta["tokens"],
        candidates=sum(len(propose(g)) for g in grouped.values()),
        flat_failure=sum(
            not any(map(success, g)) and len(set(map(reward, g))) == 1 for g in grouped.values()
        ),
    )
    return grouped, info


def audit_nominations(folder, grouped):
    out = folder / "nominations"
    meta = load(out / "summary.json")
    choices = {}
    summary = Counter()
    for f in sorted(out.glob("*.json.gz")):
        for k, r in load(f).items():
            assert k not in choices
            choices[k] = r["labels"]
            query = requests_for(grouped[k])
            assert len(r["labels"]) == query["quota"] == len(r["calls"])
            nominate(grouped[k], r["labels"])
            used = []
            for label, trace in zip(r["labels"], r["calls"], strict=True):
                prompt, legal = prompts_for(tokenizer("selector"), query, used)
                assert label in legal
                assert hashlib.sha256(prompt.encode()).hexdigest() == trace["prompt_sha256"]
                assert trace["input_tokens"] > 0 and 0 < trace["output_tokens"] <= 8
                for field in ("input_tokens", "output_tokens", "cached"):
                    summary[field] += trace[field]
                summary["calls"] += 1
                used.append(label)
    assert list(choices) == list(grouped) and len(choices) == meta["tasks"]
    assert all(meta[k] == v for k, v in summary.items())
    return choices, dict(summary)


def audit_selection(folder, size, arm, grouped, choices=None, decode=True):
    out = folder / arm
    meta = load(out / "selection.json")
    evidence = load(out / "evidence.json.gz")
    selected = load(out / "starts.json.gz")
    assert list(evidence) == list(grouped) and meta["tasks"] == len(grouped)
    proposals = []
    for k, g in grouped.items():
        candidates = propose(g) if arm == "self" else nominate(g, choices[k])
        assert len(candidates) == len(propose(g))
        proposals.extend(candidates)
    assert meta["slots"] == len(proposals)
    totals = Counter()
    j = accepted = rejected = probe_steps = probe_tokens = 0
    records = defaultdict(list)
    for f in sorted((out / "probes").glob("*.json.gz")):
        raw = load(f)
        assert f.name == f"{j:05}.json.gz"
        assert raw["candidates"] == proposals[j : j + len(raw["candidates"])]
        j += len(raw["candidates"])
        totals.update(raw["costs"])
        rows = raw["probes"]
        offset = 0
        for c, res in zip(raw["candidates"], raw["evidence"], strict=True):
            k = c["task_id"]
            records[k].append(res)
            if "rejected" in res:
                assert res == dict(c, verified=False, useful=False, rejected="replay")
                rejected += 1
                continue
            group = rows[offset : offset + GROUP]
            offset += GROUP
            source = grouped[k][c["source_idx"]]
            assert 0 < c["depth"] < len(source["steps"])
            assert c["witness"] == success(source)
            for tr in group:
                check_episode(tr, size, decode=decode)
                assert prefix(tr, c["depth"]) == prefix(source, c["depth"])
                probe_steps += len(tr["steps"]) - tr["start"]
                probe_tokens += tokens(tr)
            assert assess(c, group) == res
            accepted += 1
        assert offset == len(rows)
    assert j == accepted + rejected == meta["slots"] and rejected == meta["rejected"]
    assert accepted * GROUP == meta["probe_episodes"]
    assert totals == Counter(meta["counts"])
    assert totals["validation_resets"] == meta["slots"]
    assert totals["generated"] == probe_tokens == meta["probe_tokens"]
    assert totals["new_actions"] == probe_steps
    starts = {}
    deferred = []
    immediate = new = 0
    for k, g in grouped.items():
        decision = choose(g, records[k])
        assert decision == evidence[k]
        if decision["deferred"]:
            deferred.append(k)
        winner = decision["selected"]
        if winner:
            assert winner["useful"] and winner["verified"]
            assert winner["witness"] or winner["wins"] > 0
            immediate += int(winner["immediate_pairs"] > 0)
            new += int(not winner["witness"])
            starts[k] = prefix(g[winner["source_idx"]], winner["depth"])
    assert selected == dict(starts=starts, deferred=deferred)
    assert meta["immediate"] == immediate and meta["new_success"] == new
    assert meta["selected"] == len(starts) and meta["deferred"] == len(deferred)
    return dict(
        slots=j,
        verified_replay=accepted,
        rejected=rejected,
        probe_episodes=accepted * GROUP,
        probe_tokens=probe_tokens,
        selected=len(starts),
        immediate=immediate,
        from_failure=new,
        deferred=len(deferred),
        start_file_sha256=file_hash(out / "starts.json.gz"),
    )


def standardized(scores):
    """Match TRL single-reward scale_rewards='group' in float32."""
    r = np.asarray(scores, dtype=np.float32).reshape(-1, GROUP)
    return ((r - r.mean(axis=1, keepdims=True)) / (r.std(axis=1, ddof=1, keepdims=True) + 1e-4)).ravel()


def check_mask(row, chat):
    p, c, m = chat.train(row)
    actor = [token for step in row["steps"][row["start"] :] for token in step["ids"]]
    assert actor == [v for v, keep in zip(c, m, strict=True) if keep]
    assert p == chat.live(prefix(row, row["start"]))
    return len(p), len(c) - len(actor)


def audit_run(plan, size, env, arm, seed, decode=True):
    cfg = training_config(plan, size, env, arm, seed)
    folder = RUNS / size / env
    out = folder / arm / f"seed-{seed}"
    assert load(out / "config.json") == cfg
    meta = load(out / "complete.json")
    assert all(meta[k] == v for k, v in cfg.items()) and meta["trl"] == "1.4.0"
    assert meta["initial_adapter"] != meta["final_adapter"] == saved_adapter(out / "adapter")
    custom = arm != "baseline"
    source = folder / arm / "starts.json.gz"
    picks = load(source) if custom else dict(starts={}, deferred=[])
    identity = load(out / "identity.json")
    assert identity == meta["identity"]
    assert identity["starts_sha256"] == (file_hash(source) if custom else None)
    pool = tasks(env, "train")
    assert identity["train_sha256"] == object_hash(pool)
    schedule = Schedule(pool, picks["starts"], picks["deferred"], seed)
    chat = Chat(tokenizer(size)) if decode else None
    counts = Counter()
    events = Counter()
    total = Counter()
    used_tasks = set()
    time_update = time_sample = 0.0
    for i in range(meta["iteration"]):
        batch = load(out / f"episodes/{i:05}.json.gz")
        rows = batch.pop("traces")
        assert batch == load(out / f"steps/{i:05}.json")
        assert batch["iteration"] == i and 0 < len(rows) <= cfg["batch"] and len(rows) % GROUP == 0
        assert batch["policy_seed"] == seed_for(seed, size, env, "update", i)
        assert batch["token_start"] == total["generated"]
        remaining = cfg["budget"] - batch["token_start"]
        avg = total["full_group_tokens"] / max(1, total["groups"])
        expected = min(cfg["batch"] // GROUP, max(1, int(remaining / max(1, 1.35 * avg))))
        assert len(rows) == expected * GROUP
        final = total["generated"] >= cfg["budget"] * (1 - cfg["last_fraction"])
        assert batch["final"] == final
        keys = schedule.take(expected, total["updates"], final)
        dropped = batch["discarded"]
        for k in dropped:
            assert k in keys and schedule.get_start(k)["start"] > 0
            schedule.state[k] = Stage(visits=schedule.state[k].visits)
        full = []
        records = []
        ev = Counter()
        if dropped:
            ev["invalid_replay"] = len(dropped)
        for j, k in enumerate(keys):
            used_tasks.add(k)
            group = rows[j * GROUP : (j + 1) * GROUP]
            start = schedule.get_start(k)
            d = start["start"]
            if final or not custom:
                assert d == 0
            for t in group:
                check_episode(t, size, complete=finished(t), decode=decode)
                assert t["task"] == schedule.items[k] and t["start"] == d
                assert t["initial"] == group[0]["initial"]
                if d:
                    assert prefix(t, d) == start
            if not all(map(finished, group)):
                assert batch["token_end"] == cfg["budget"]
                ev["incomplete"] += 1
                continue
            full.extend(group)
            event = schedule.state[k].observe(group, final)
            ev[event] += 1
            records.append(
                dict(
                    key=k,
                    start=d,
                    after=schedule.state[k].depth,
                    event=event,
                    rewards=list(map(reward, group)),
                    wins=sum(map(success, group)),
                )
            )
            total["continued_groups"] += int(d > 0)
            total["final_groups"] += int(final)
        assert batch["groups"] == records and batch["events"] == dict(ev)
        events.update(ev)
        actual = sum(map(tokens, rows))
        full_cost = sum(map(tokens, full))
        total["generated"] += actual
        total["full_group_tokens"] += full_cost
        total["groups"] += len(records)
        assert total["generated"] == batch["token_end"] <= cfg["budget"]
        assert actual == batch["counts"]["generated"]
        assert batch["counts"]["new_actions"] == sum(len(t["steps"]) - t["start"] for t in rows)
        assert batch["counts"]["replay_actions"] >= sum(t["start"] for t in rows)
        if not dropped:
            assert batch["counts"]["replay_actions"] == sum(t["start"] for t in rows)
        counts.update(batch["counts"])
        stats = batch["stats"]
        assert stats["masked_actions"] == full_cost
        adv = standardized([reward(t) for t in full])
        np.testing.assert_allclose(adv, stats["advantages"], rtol=2e-4, atol=4e-4)
        active = sum(len(set(s["rewards"])) > 1 for s in records)
        assert stats["active_groups"] == active
        assert stats["updated"] == bool(active) and math.isfinite(stats["gradient_norm"])
        if full:
            assert stats["signal_tokens"] == sum(
                tokens(t) for t, v in zip(full, stats["advantages"], strict=True) if v != 0
            )
            total["signal_tokens"] += stats["signal_tokens"]
            if decode:
                lengths = [check_mask(t, chat) for t in full]
                assert stats["prompt_tokens"] == [x[0] for x in lengths]
                assert stats["observation_tokens"] == [x[1] for x in lengths]
        total["active_groups"] += active
        total["updates"] += int(stats["updated"])
        time_sample += batch["rollout_seconds"]
        time_update += stats["update_seconds"]
    for key in (
        "generated",
        "full_group_tokens",
        "groups",
        "updates",
        "active_groups",
        "continued_groups",
        "final_groups",
    ):
        assert meta[key] == total[key]
    assert counts == Counter(meta["counts"]) and events == Counter(meta["events"])
    assert total["generated"] == cfg["budget"] and total["final_groups"] > 0
    assert total["updates"] and total["signal_tokens"] <= total["full_group_tokens"]
    return dict(
        model=size,
        env=env,
        arm=arm,
        seed=seed,
        **total,
        events=dict(events),
        visited=len(used_tasks),
        replayed=counts["replay_actions"],
        new_actions=counts["new_actions"],
        initial=meta["initial_adapter"],
        final=meta["final_adapter"],
        rollout_s=time_sample,
        update_s=time_update,
    )


def audit_test(plan, size, env, arm, seed, decode=True, part="test", *, eval_root=None):
    items = tasks(env, part)
    base = arm == "base"
    folder = RUNS / size / env
    out = folder if base else folder / arm / f"seed-{seed}"
    digest = None if base else load(out / "complete.json")["final_adapter"]
    path = out / part if eval_root is None else eval_root / out.relative_to(RUNS) / part
    meta = load(path / "summary.json")
    identity = sample_identity(
        env, size, part, items, SEED, plan["envs"][env]["test_batch"], 1, 0.0, digest
    )
    assert meta["identity"] == load(path / "manifest.json") == identity
    rows = [t for f in sorted(path.glob("*.json.gz")) for t in load(f)]
    assert [t["task"] for t in rows] == items and len(rows) == meta["episodes"] == meta["tasks"]
    assert meta["group"] == 1 and meta["temperature"] == 0 and meta["split"] == part
    assert meta["counts"]["replay_actions"] == 0
    for t in rows:
        check_episode(t, size, decode=decode)
        assert t["start"] == 0
    assert meta["tokens"] == sum(map(tokens, rows))
    assert meta["successes"] == sum(map(success, rows))
    assert math.isclose(meta["mean_reward"], sum(map(reward, rows)) / len(rows), abs_tol=1e-10)
    return dict(
        model=size,
        env=env,
        arm=arm,
        seed=seed,
        part=part,
        episodes=len(rows),
        tokens=meta["tokens"],
        initial_states=object_hash([t["initial"] for t in rows]),
        policy=digest,
    )
