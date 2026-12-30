"""Independent, simulator-free reconciliation of published TTE panels, choices and costs."""

import csv
import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from tgte.core import N, digest, instruction, read, write
from tgte.tte_inventory import describe
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS, Panel
from tgte.tte_pool import R
from tgte.tte_results import open_frozen
from tgte.tte_run import blocks, selection_hash
from tgte.tte_select import METHODS


def check_seeds(panel, seen):
    """Prove disjointness using expected seeds and the digests from raw log reconciliation."""
    env = panel.env
    out = {}
    for stage in ("base", "table", "rebase", "retest"):
        data = read(R / f"{env}-{stage}.json")
        if stage in ("rebase", "retest"):
            assert data["selection_hash"] == selection_hash(env)
        panel.trials(stage)
        expected = []
        for alias in ALIASES:
            for path, jobs, _ in blocks(env, alias, stage):
                assert path.name in data["policies"][alias]["files"]
                expected.extend(row["seed"] for row in jobs)
        assert data["seed_sha256"] == digest(expected)
        assert not seen.intersection(expected)
        assert len(set(expected)) == len(expected)
        seen.update(expected)
        replay = read(R / f"{env}-{stage}-replay.json")
        assert replay["every"] == 1
        assert replay["totals"]["episodes"] == len(expected)
        assert replay["totals"]["actions"] == sum(x["cost"]["actions"] for x in data["policies"].values())
        assert len(set(replay["files"])) == sum(len(v["files"]) for v in data["policies"].values())
        out[stage] = replay["totals"]
    return out


def check_export(panel, records):
    env = panel.env
    ns = len(panel.ids)
    arr = panel.trials("retest").sum(-1)
    ids = {item: i for i, item in enumerate(panel.ids)}
    track = defaultdict(list)
    with (R / f"{env}-choices.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            s, a, k, m = row["holdout"], row["model"], row["k"], row["method"]
            i = ids[row["parent"]]
            fold, pos = divmod(i, ns // 5)
            j = int(row["j"])
            assert 0 <= j < panel.width and fold == int(row["fold"])
            assert j == records[s][a][fold]["budgets"][k]["decisions"][m][pos]
            w = int(arr[ALIASES.index(a), i, j])
            assert w == int(row["retest_wins"])
            assert abs(w / N - 0.5) == float(row["deviation"])
            assert (2 <= w <= 6) == int(row["moderate"])
            group = track[s, k, a, m]
            assert len(group) == i
            group.append(w)
    assert len(track) == len(SPLITS) * len(BUDGETS) * len(ALIASES) * len(METHODS)
    summary = read(R / f"{env}-results.json")
    for s in SPLITS:
        for budget in BUDGETS:
            k = str(budget)
            for m in METHODS:
                vals = np.array([track[s, k, a, m] for a in ALIASES])
                assert vals.shape == (len(ALIASES), ns)
                for ai, a in enumerate([*ALIASES, "macro"]):
                    y = vals if a == "macro" else vals[ai]
                    stats = summary[s]["budgets"][k][a][m]
                    metrics = {
                        "deviation": np.abs(y / N - 0.5),
                        "success": y / N,
                        "zero": y == 0,
                        "moderate": (y >= 2) & (y <= 6),
                    }
                    for name, v in metrics.items():
                        assert abs(stats[name]["point"] - float(v.mean())) < 1e-10
    unique = set()
    with gzip.open(R / f"{env}-tasks.jsonl.gz", "rt") as f:
        for line in f:
            item = json.loads(line)
            s, a, i, j = item["holdout"], item["agent"], item["parent"], item["j"]
            m = panel.menus[i]
            c = m["choices"][j]
            expected = instruction(m["task"], c["edit"]) if env == "web" else c["instruction"]
            assert item["edit"] == c["edit"] and expected == item["instruction"]
            assert item["wins"] == track[s, "32", a, "tte"][ids[i]]
            fold, pos = divmod(ids[i], ns // 5)
            locked = records[s][a][fold]["budgets"]["32"]
            assert j == locked["decisions"]["tte"][pos]
            assert abs(locked["predicted"]["tte"][pos][j] - item["predicted"]) < 1e-12
            assert (s, a, i) not in unique
            unique.add((s, a, i))
    assert len(unique) == ns * len(SPLITS) * len(ALIASES)
    return dict(decisions=len(track) * ns, generated_tasks=len(unique), conditions=len(track))


def main():
    seen = set()
    aggregate = Counter()
    devices = Counter()
    out = {}
    for env in ["web", "alf"]:
        panel = Panel.open(env)
        assert describe(panel) == read(R / f"{env}-inventory.json")
        records = open_frozen(panel)
        independent = read(R / f"{env}-restricted.json")
        assert independent["predictions_sha256"] == digest(records)
        assert independent["max_absolute_error"] <= 1e-10
        assert (
            independent["checked_choices"] == len(SPLITS) * len(ALIASES) * len(BUDGETS) * len(panel.ids) * 3
        )
        assert independent["checked_scores"] == independent["checked_choices"] * panel.width
        replays = check_seeds(panel, seen)
        exports = check_export(panel, records)
        costs = read(R / f"{env}-results.json")["physical"]
        assert sum(costs["devices"].values()) == costs["total"]["episodes"]
        devices.update(costs["devices"])
        aggregate.update(costs["total"])
        ver = read(R / f"{env}-verification.json")
        assert ver["menus"] == digest(panel.menus)
        assert ver["stats"]["edits"] == len(panel.ids) * panel.width
        out[env] = dict(
            parents=len(panel.ids), edits=panel.width * len(panel.ids), replays=replays, **exports
        )
    assert set(devices) == {"0", "1", "2", "3"} and len(seen) == aggregate["episodes"] == 508800
    out.update(
        unique_seeds=len(seen), devices=devices, totals=aggregate, gpu_hours=aggregate["seconds"] / 3600
    )
    print(out)
    write(R / "audit.json", out)


if __name__ == "__main__":
    main()
