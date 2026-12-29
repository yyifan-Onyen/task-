"""Success/failure bifurcations, admissible nominations and probe ranking."""

from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path
from statistics import pvariance

from tgte.io import load
from tgte.rollout import GROUP, finished, prefix, reward, success, tokens
from tgte.splits import tasks

SLOTS = 2


def groups_from(directory):
    """Load complete, grouped, initial-policy episodes only."""
    directory = Path(directory)
    meta = load(directory / "summary.json")
    assert meta["split"] == "train" and meta["group"] == GROUP
    traces = [t for path in sorted(directory.glob("*.json.gz")) for t in load(path)]
    expected = tasks(meta["env"], "train")[: meta["tasks"]]
    assert len(traces) == len(expected) * GROUP == meta["episodes"]
    assert sum(map(tokens, traces)) == meta["tokens"]
    grouped = {}
    for i, t in enumerate(expected):
        group = traces[i * GROUP : (i + 1) * GROUP]
        assert all(
            r["task"] == t and r["start"] == 0 and finished(r) and r["initial"] == group[0]["initial"]
            for r in group
        )
        grouped[t["id"]] = group
    return grouped


def history_key(trace, depth):
    return tuple((s["action"], s["state"]["obs"]) for s in trace["steps"][:depth])


def common_depth(a, b):
    if a["task"] != b["task"] or a["initial"] != b["initial"]:
        raise ValueError("Different initial states")
    for i, (left, right) in enumerate(zip(a["steps"], b["steps"])):
        if left["action"] != right["action"] or left["state"]["obs"] != right["state"]["obs"]:
            return i
    return min(len(a["steps"]), len(b["steps"]))


def position_id(i, d):
    return f"{'ABCD'[i]}{d:02}"


def menu(group):
    """One position per distinct nonterminal history, success witness preferred."""
    catalog = {}
    if all(map(success, group)):
        return catalog
    order = sorted(range(GROUP), key=lambda i: (not success(group[i]), -reward(group[i]), i))
    for i in order:
        row = group[i]
        for d in range(1, min(len(row["steps"]), row["task"]["limit"])):
            if row["steps"][d - 1]["state"]["done"]:
                break
            key = history_key(row, d)
            if key not in catalog:
                catalog[key] = dict(
                    position=position_id(i, d),
                    source_idx=i,
                    depth=d,
                    task_id=row["task"]["id"],
                    witness=success(row),
                )
    return catalog


def propose(group, slots=SLOTS):
    """At most two attempts. Never hand off after the divergent action."""
    good = [i for i, t in enumerate(group) if success(t)]
    bad = [i for i, t in enumerate(group) if not success(t)]
    choices = menu(group)
    if not choices:
        return []
    freq = Counter()
    diverged_at_root = False
    for i, j in itertools.product(good, bad):
        a, b = group[i], group[j]
        d = common_depth(a, b)
        if d >= min(len(a["steps"]), len(b["steps"])):
            continue
        if a["steps"][d]["action"] == b["steps"][d]["action"]:
            continue
        if d == 0:
            diverged_at_root = True
        else:
            key = history_key(a, d)
            if key in choices:
                freq[key] += 1
    ranked = sorted(freq, key=lambda k: (-freq[k], -len(k), choices[k]["position"]))
    out = [dict(choices[k], reason="branch", support=freq[k]) for k in ranked[:slots]]
    used = {c["position"] for c in out}
    if not good or diverged_at_root or not out:
        sources = good or sorted(bad, key=lambda i: (-reward(group[i]), i))
        # Prefer mid and late on different failed attempts when possible.
        for n, (num, den) in enumerate([(1, 2), (3, 4)]):
            for i in sources[n:] + sources[:n]:
                tr = group[i]
                length = len(tr["steps"])
                d = max(1, (num * length) // den)
                if d >= length:
                    continue
                key = history_key(tr, d)
                if key not in choices or choices[key]["position"] in used:
                    continue
                tag = ("win" if good else "loss") + ("_mid" if n == 0 else "_late")
                out.append(dict(choices[key], reason=tag, support=0))
                used.add(choices[key]["position"])
                break
    return out[:slots]


def nominate(group, positions):
    """Convert external labels to pointers. No selector text can enter training."""
    options = {c["position"]: c for c in menu(group).values()}
    if len(positions) != len(propose(group)) or len(set(positions)) != len(positions):
        raise ValueError("Reference selector must use the same number of distinct slots")
    return [dict(options[p], reason="reference", support=0) for p in positions]


def assess(candidate, group):
    """Use actual final scores, including partial rewards and negative failures."""
    if len(group) != GROUP or not all(finished(t) for t in group):
        raise ValueError("Incomplete probe group")
    d = candidate["depth"]
    assert all(
        t["task"]["id"] == candidate["task_id"] and t["start"] == d and prefix(t, d) == prefix(group[0], d)
        for t in group
    )
    scores = list(map(reward, group))
    actions = [tr["steps"][d]["action"] for tr in group]
    wins = sum(map(success, group))
    pairs = [(i, j) for i, j in itertools.combinations(range(GROUP), 2) if scores[i] != scores[j]]
    split = [abs(scores[i] - scores[j]) for i, j in pairs if actions[i] != actions[j]]
    verified = bool(candidate["witness"] or wins)
    useful = verified and bool(wins or pairs)
    return dict(
        candidate,
        rewards=scores,
        first_actions=actions,
        wins=wins,
        verified=verified,
        useful=useful,
        difference_pairs=len(pairs),
        immediate_pairs=len(split),
        immediate_gap=sum(split),
        variance=pvariance(scores),
    )


def choose(group, evidence):
    """Tie-break by variance, then shorter replay. Flat failed originals wait."""
    valid = [e for e in evidence if e.get("useful")]
    selected = max(
        valid,
        key=lambda e: (e["immediate_pairs"] > 0, e["immediate_gap"], e["variance"], -e["depth"]),
        default=None,
    )
    uniform_failure = not any(map(success, group)) and len(set(map(reward, group))) == 1
    return dict(
        task=group[0]["task"],
        initial_rewards=list(map(reward, group)),
        original_wins=sum(map(success, group)),
        deferred=selected is None and uniform_failure,
        selected=selected,
        evidence=evidence,
    )
