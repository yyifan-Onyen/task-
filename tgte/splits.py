"""Deterministic, model-independent instance splits, fixed before rollouts."""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALF_ROOT = Path(os.environ.get("ALFWORLD_DATA", Path.home() / ".cache/alfworld")) / "json_2.1.1"
SEED = 20261228
STEPS = {"alfworld": 30, "sciworld": 30, "webshop": 12}


def draw(buckets, n, rng):
    """Round robin over shuffled task families, exhausting small buckets."""
    values = [buckets[k][:] for k in sorted(buckets)]
    for v in values:
        rng.shuffle(v)
    out = []
    while len(out) < n and any(values):
        for v in values:
            if v and len(out) < n:
                out.append(v.pop())
    if len(out) != n:
        raise ValueError(f"Too few examples: wanted {n} got {len(out)}")
    rng.shuffle(out)
    return out


def alfworld(rng):
    def games(split):
        buckets = collections.defaultdict(list)
        for f in sorted((ALF_ROOT / split).glob("*/*/game.tw-pddl")):
            if "Sliced" in str(f) or "movable" in str(f):
                continue
            if not json.loads(f.read_text()).get("solvable"):
                continue
            key = f.parent.parent.name.split("-")[0]
            buckets[key].append(dict(id=str(f.relative_to(ALF_ROOT)), family=key))
        return buckets

    seen = set()
    train = {}
    for family, tasks in games("train").items():
        rng.shuffle(tasks)
        train[family] = []
        for t in tasks:
            # At most one trial of a particular task and room.
            signature = t["id"].split("/")[1]
            if signature not in seen:
                train[family].append(t)
                seen.add(signature)
    sample = draw(train, 252, rng)
    test = games("valid_unseen")
    return dict(train=sample[:240], dev=sample[240:], test=draw(test, sum(map(len, test.values())), rng))


def sciworld(rng):
    from scienceworld import ScienceWorldEnv

    env = ScienceWorldEnv("", envStepLimit=STEPS["sciworld"])
    out = {k: {} for k in ("train", "dev", "test")}
    try:
        for name in sorted(env.get_task_names()):
            env.load(name, 0, "")
            for part in out:
                ids = getattr(env, f"get_variations_{part}")()
                out[part][name] = [dict(id=f"{name}/{v}", family=name) for v in sorted(ids)]
    finally:
        env.close()
    return dict(
        train=draw(out["train"], 240, rng), dev=draw(out["dev"], 30, rng), test=draw(out["test"], 240, rng)
    )


def webshop(rng):
    goals = json.loads((ROOT / "data/webshop/goals.json").read_text())

    def natural(g):
        return g["instruction_text"].split(", and price lower than")[0].casefold().strip().rstrip(".")

    def item(i):
        return dict(id=str(i), family=goals[i]["category"])

    test = [item(i) for i in range(500)]
    used_asins = {g["asin"] for g in goals[:500]}
    used_texts = {natural(g) for g in goals[:500]}

    def sample(start, end, size):
        indices = list(range(start, end))
        rng.shuffle(indices)
        items = []
        for i in indices:
            g = goals[i]
            if g["asin"] in used_asins or natural(g) in used_texts:
                continue
            used_asins.add(g["asin"])
            used_texts.add(natural(g))
            items.append(item(i))
            if len(items) == size:
                break
        assert len(items) == size
        return items

    dev = sample(500, 1500, 24)
    return dict(train=sample(1500, len(goals), 384), dev=dev, test=test)


def build(name):
    split = globals()[name](random.Random(SEED))
    ids = set()
    for part, tasks in split.items():
        for i, t in enumerate(tasks):
            assert t["id"] not in ids
            ids.add(t["id"])
            t.update(env=name, limit=STEPS[name], seed=SEED + len(ids), split=part)
        print(name, part, len(tasks), collections.Counter(x["family"] for x in tasks))
    out = ROOT / "configs/splits"
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{name}.json").write_text(json.dumps(split, indent=2, ensure_ascii=False) + "\n")


def tasks(name, part):
    if part == "extended":
        if name != "sciworld":
            raise ValueError("Only ScienceWorld has an extended test partition")
        return json.loads((ROOT / "configs/splits/sciworld_extended.json").read_text())
    return json.loads((ROOT / f"configs/splits/{name}.json").read_text())[part]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("env", choices=list(STEPS))
    build(parser.parse_args().env)
