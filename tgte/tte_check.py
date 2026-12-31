"""Independent, simulator-free reconciliation of published TTE panels, choices and costs."""

import csv
import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from tgte.core import N, digest, instruction, read, write
from tgte.tte_inventory import describe
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS, Panel
from tgte.tte_pool import SEED, R, W
from tgte.tte_results import open_frozen
from tgte.tte_run import blocks, selection_hash
from tgte.tte_select import METHODS, PROBES


def check_seeds(panel, seen):
    """Prove disjointness using expected seeds and the digests from raw log reconciliation."""
    env = panel.env
    out = {}
    for stage in ("base", "table", "rebase", "retest"):
        data = read(R / f"{env}-{stage}.json")
        if stage in ("rebase", "retest"):
            assert data["selection_hash"] == selection_hash(env)
        panel.trials(stage)
        expected, paths = [], set()
        for alias in ALIASES:
            for path, jobs, _ in blocks(env, alias, stage):
                assert path.name in data["policies"][alias]["files"]
                paths.add(str(path.relative_to(W)))
                expected.extend(row["seed"] for row in jobs)
        assert data["seed_sha256"] == digest(expected)
        assert not seen.intersection(expected)
        assert len(set(expected)) == len(expected)
        seen.update(expected)
        replay = read(R / f"{env}-{stage}-replay.json")
        assert replay["every"] == 1
        assert replay["totals"]["episodes"] == len(expected)
        assert replay["totals"]["actions"] == sum(x["cost"]["actions"] for x in data["policies"].values())
        assert replay["blocks"] == len(replay["files"]) == len(paths)
        assert set(replay["files"]) == paths
        assert len(paths) == sum(len(v["files"]) for v in data["policies"].values())
        out[stage] = replay["totals"]
    return out


def paired_estimates(values, counts):
    """Rebuild intervals directly from parent score differences, before resampling."""
    data = np.stack(list(values.values()))
    assert data.shape[1] == counts.shape[1]
    samples = (data @ counts.T) / data.shape[1]
    centre = data.mean(1)
    stats = []
    for ref in (None, "tte", "structural"):
        if ref:
            order = {key: i for i, key in enumerate(values)}
            col = [order[(ref, metric)] for _, metric in values]
            raw = data[col] - data
            observed = raw.mean(1)
            draws = (raw @ counts.T) / data.shape[1]
        else:
            observed, draws = centre, samples
        stats.append(np.column_stack((observed, np.percentile(draws, (2.5, 97.5), axis=1).T)))
    return dict(zip(values, np.stack(stats, axis=1), strict=True))


def check_summary(panel, records, track, truth, summary):
    """Verify every numerical entry of the long table, including paired intervals and actual costs."""
    n = len(panel.ids)
    ids = np.random.default_rng(SEED).integers(n, size=(10000, n))
    counts = np.zeros_like(ids, dtype=np.float64)
    np.add.at(counts, (np.arange(len(ids))[:, None], ids), 1)
    table = {}
    with (R / f"{panel.env}-summary.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = tuple(r[x] for x in ("holdout", "k", "model", "method", "metric"))
            assert key not in table
            table[key] = r
    size = len(table)
    for s in SPLITS:
        for budget in BUDGETS:
            k = str(budget)
            scores = {}
            for m in METHODS:
                w = np.array([track[s, k, a, m] for a in ALIASES])
                scores[m, "success"] = w / N
                scores[m, "deviation"] = np.abs(w - N / 2) / N
                scores[m, "zero"] = (w == 0).astype(float)
                scores[m, "moderate"] = np.isin(w, [2, 3, 4, 5, 6]).astype(float)
                if m not in PROBES:
                    pred = np.empty_like(truth, dtype=float)
                    for j, a in enumerate(ALIASES):
                        for fold in records[s][a]:
                            source = fold if m in fold["predicted"] else fold["budgets"][k]
                            pred[j, fold["test"]] = source["predicted"][m]
                    residual = pred - truth / N
                    scores[m, "prediction_mae"] = np.abs(residual).mean(-1)
                    scores[m, "prediction_mse"] = (residual**2).mean(-1)
            for ai, a in enumerate([*ALIASES, "macro"]):
                by_parent = {k_: v.mean(0) if a == "macro" else v[ai] for k_, v in scores.items()}
                for (m, metric), expected in paired_estimates(by_parent, counts).items():
                    row = table.pop((s, k, a, m, metric))
                    stats = summary[s]["budgets"][k][a][m]
                    for field, amount in stats["cost_per_fold"].items():
                        assert int(row[field]) == amount
                    for j, key in enumerate(("", "tte_minus", "structural_minus")):
                        z = stats[key][metric] if key else stats[metric]
                        assert np.max(np.abs(expected[j] - [z["point"], *z["ci95"]])) < 1e-12
                        fields = ("point", "lo", "hi") if not key else (key, key + "_lo", key + "_hi")
                        assert np.max(np.abs(expected[j] - [float(row[x]) for x in fields])) < 5.1e-11
    assert not table
    return size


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
    assert all(len(v) == ns for v in track.values())
    checked = check_summary(panel, records, track, arr, summary)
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
    return dict(
        decisions=len(track) * ns, generated_tasks=len(unique), conditions=len(track), summary_rows=checked
    )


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
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain active.")
    main()
