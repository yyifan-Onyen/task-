"""Validation, fixed original/control pool, and paired estimates."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from tgte.core import K, M, digest, instruction, passes, read, seeds, write
from tgte.solve import jobs_for, outcome


def screen(parent, child, m=M):
    return child >= 1 and parent - child >= m


def key(v):
    return v["task"]["id"], digest(v["edit"])


def original(tasks):
    return [dict(task=t, edit=None) for t in tasks]


def control(t):
    # For displayed prices in cents, < P is exactly equivalent to <= P-1.
    return dict(field="max_cents", value=t["below"] - 1)


def save_spec(file, variants, **meta):
    unique = {key(v): v for v in variants}
    spec = dict(variants=list(unique.values()), **meta)
    spec["sha256"] = digest(spec)
    if file.exists() and read(file) != spec:
        raise RuntimeError(f"Refusing to overwrite {file} with a different pool")
    write(file, spec)


def groups(folder, variants, phase, policy):
    expected = {(key(j), j["repeat"]): j for j in jobs_for(variants, phase, policy)}
    grouped = defaultdict(list)
    for path in sorted(folder.glob("*.json")):
        batch = read(path)
        assert batch["phase"] == phase and batch["model"]["policy"] == policy
        for r in batch["rows"]:
            j = expected.pop((key(r), r["repeat"]))
            assert all(j[k] == r[k] for k in j)
            assert len(r["frames"]) == len(r["steps"]) + 1
            assert 0 < len(r["steps"]) <= K
            assert not any(f["done"] for f in r["frames"][:-1])
            assert r["frames"][-1]["done"] or len(r["steps"]) == K
            assert instruction(j["task"], j["edit"]) in r["frames"][0]["obs"]
            assert r["ok"] == passes(r["task"], outcome(r["frames"][-1]), r["edit"])
            grouped[key(r)].append(r)
    if expected:
        raise RuntimeError(f"{folder} missing {len(expected)} attempts")
    return {k: sorted(rows, key=lambda r: r["repeat"]) for k, rows in grouped.items()}


def depth(r):
    frames = r["frames"][1:-1] if r["frames"][-1]["done"] else r["frames"][1:]
    items = {f["asin"] for f in frames if f["page"] == "item_page"}
    detail = sum(f["page"] in ("features", "description", "reviews", "attributes") for f in frames)
    searches = sum(s["action"].startswith("search[") for s in r["steps"])
    return dict(
        items=len(items),
        detail=detail,
        searches=searches,
        shallow=searches == 1 and len(items) == 1 and detail == 0,
    )


def summary(rows):
    wins = [r for r in rows if r["ok"]]
    return dict(
        episodes=len(rows),
        wins=len(wins),
        shallow_wins=sum(depth(r)["shallow"] for r in wins),
        detail_wins=sum(depth(r)["detail"] > 0 for r in wins),
        any_detail=sum(depth(r)["detail"] > 0 for r in rows),
        mean_steps=float(np.mean([len(r["steps"]) for r in rows])),
        mean_items=float(np.mean([depth(r)["items"] for r in rows])),
        native_mean=float(np.mean([r["native"] for r in rows])),
        timeouts=sum(not r["frames"][-1]["done"] for r in rows),
        input_tokens=sum(s["input_tokens"] for r in rows for s in r["steps"]),
        output_tokens=sum(s["output_tokens"] for r in rows for s in r["steps"]),
    )


def interval(values):
    rng = np.random.default_rng(20261229)
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, (10000, len(values))).mean(axis=1)
    return dict(estimate=float(values.mean()), ci95=np.quantile(means, [0.025, 0.975]).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    tasks = seeds(args.config)
    base = original(tasks)
    folder = args.directory
    data = groups(folder / "probe/32b", base, "probe", "32b")
    rows = [r for rs in data.values() for r in rs]
    result = summary(rows)
    print(result)
    write(
        folder / "gate.json",
        dict(**result, wins_by_id={k[0]: sum(r["ok"] for r in rs) for k, rs in data.items()}),
    )
    if args.controls:
        controls = [dict(task=t, edit=control(t)) for t in tasks]
        save_spec(
            folder / "frozen.json",
            base + controls,
            arms=dict(Seed=[None] * len(tasks), Redundant=[control(t) for t in tasks]),
            tasks=tasks,
        )


if __name__ == "__main__":
    main()
