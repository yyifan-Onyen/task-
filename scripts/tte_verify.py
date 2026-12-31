"""Independent check of the TTE decision rules using only the Python standard library.

No training code, simulator, visualizer or scientific Python packages are imported.
First reconstruct charged allocations, rankings and choices from locked predictions
and first-round masks. Only then open the retest masks to verify evaluation points.
Confidence intervals and independent refitting are checked separately in tgte.
"""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from math import fsum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/tte"
PRIORITY = ("q8", "g12", "l8", "q4", "g4", "l3")
BUDGETS = (0, 8, 16, 32, 64)
TRIAL = dict(probe_shared="shared", probe_random="random", probe_direct="direct", probe_mean="source_mean")
ADAPTED = set("tte absolute structural unshared structural_unshared irt target target_delta".split())
STATIC = set(
    "random parent single_fit mean_fit shared structural_shared direct source_mean delta_mean".split()
)
METHODS = STATIC | ADAPTED | set(TRIAL)
SOURCES = set(
    "tte structural shared structural_shared unshared structural_unshared absolute irt mean_fit".split()
)


def load(name):
    path = ROOT / name
    with gzip.open(path, "rt") if name.endswith(".gz") else path.open() as f:
        return json.load(f)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def success_rates(env, stage, ids, width):
    log = load(f"{env}-{stage}.json")
    data = log["policies"]
    assert set(data) == set(PRIORITY)
    rates = {}
    for model, policy in data.items():
        masks = policy["masks"]
        assert set(masks) == set(ids)
        assert all(len(row) == width for row in masks.values())
        assert all(type(v) is int and 0 <= v < 256 for row in masks.values() for v in row)
        rates[model] = {i: [mask.bit_count() / 8 for mask in masks[i]] for i in ids}
    lock = load(f"{env}-lock.json")
    assert log["menus"] == lock["menus"]
    if stage == "retest":
        paths = [ROOT / f"{env}-{p}" for p in ("lock.json", "predictions.json.gz", "stress-lock.json.gz")]
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        assert log["selection_hash"] == fingerprint(hashes)
    else:
        ordered = [[v[0] if stage == "base" else v for v in rows.values()] for rows in rates.values()]
        assert fingerprint(ordered) == lock[stage]
    return rates


@lru_cache(maxsize=None)
def tied_order(env, parent, width):
    return sorted(range(width), key=lambda j: fingerprint(["tie", env, parent, j]))


def allocate_trials(n, slots):
    """Enumerate pairs first, then one slot at a time in the recorded order."""
    result = [0] * n
    assert slots >= 0 and slots % 2 == 0
    for i in range(n):
        if not slots:
            return result
        result[i] += 2
        slots -= 2
    for i in range(slots):
        result[i % n] += 1
    return result


def accounting(m, width, n, pairs, ns):
    """Count versions from the actual prefix, then translate to eight attempts per version."""
    rule = TRIAL.get(m, m)
    calibrated = pairs if m in ADAPTED else []
    unique = {i for i, _ in pairs}
    t = n if rule not in {"direct", "source_mean", "random"} else 0
    slots = n + len(pairs) + len(unique) - t if m in TRIAL else 0
    alloc = allocate_trials(n, slots)
    assert max(alloc) <= width
    train_sources = ns if rule in SOURCES else int(rule == "single_fit")
    test_sources = {"direct": 1, "source_mean": ns, "delta_mean": ns}.get(rule, 0)
    cost = dict(
        cal_base=len({i for i, _ in calibrated}),
        cal_edit=len(calibrated),
        test_base=t,
        candidates=sum(alloc),
    )
    cost.update(
        target=sum(cost.values()),
        evaluation=n,
        source_train=train_sources * 3 * n * (1 + width),
        source_test=test_sources * n * (width + int(rule == "delta_mean")),
    )
    return {key: 8 * value for key, value in cost.items()}, alloc


def select(row, order, count, read):
    """Use a stable minimum, so a tie after probing retains the predicted preference."""
    assert all(0 <= p <= 1 for p in row) and len(row) == len(order)
    ranked = sorted(order, key=lambda j: abs(row[j] - 0.5))
    if not count:
        return ranked[0]
    assert 2 <= count <= len(row)
    return min(ranked[:count], key=lambda j: abs(read(j) - 0.5))


def prefix(env, fold, ids, n, width):
    start = n * ((fold + 1) % 5)
    parents = sorted(range(start, start + n), key=lambda i: fingerprint([20261230, env, fold, ids[i]]))
    edits = {
        i: sorted(range(width), key=lambda j: fingerprint([20261230, "pair", ids[i], j])) for i in parents
    }
    return [[i, edits[i][j]] for j in range(width) for i in parents][:64]


def empirical(source, base, table, a, parent, width):
    base_target = base[a][parent][0]
    p = [sum(table[s][parent][j] for s in source) / len(source) for j in range(width)]
    avg = []
    for j in range(width):
        delta = sum(base[s][parent][0] - table[s][parent][j] for s in source) / len(source)
        avg.append(min(1.0, max(0.0, base_target - delta)))
    return dict(
        parent=[base_target] * width,
        random=[0.5] * width,
        direct=table[source[0]][parent],
        source_mean=p,
        delta_mean=avg,
    )


def decisions(env, ids, width, record):
    base = success_rates(env, "base", ids, 1)
    table = success_rates(env, "table", ids, width)
    assert set(record) == {"agent", "family"}
    n = len(ids) // 5
    output = {}
    schedules = {}
    for split, agents in record.items():
        assert set(agents) == set(PRIORITY)
        for a, blocks in agents.items():
            src = [s for s in PRIORITY if s != a and (split == "agent" or s[0] != a[0])]
            assert len(blocks) == 5
            for fold, block in enumerate(blocks):
                assert block["sources"] == src and block["target"] == a and block["fold"] == fold
                test = list(range(n * fold, n * (fold + 1)))
                assert block["test"] == test
                assert block["calibration"] == prefix(env, fold, ids, n, width)
                assert set(block["budgets"]) == {str(k) for k in BUDGETS}
                fixed = block["predicted"]
                assert set(fixed) == STATIC
                for pos, index in enumerate(test):
                    truth = empirical(src, base, table, a, ids[index], width)
                    for m, v in truth.items():
                        assert fixed[m][pos] == v
                for label, saved in block["budgets"].items():
                    pairs = block["calibration"][: int(label)]
                    assert set(saved["predicted"]) == ADAPTED
                    assert set(saved["cost"]) == set(saved["decisions"]) == METHODS
                    scores = {**fixed, **saved["predicted"]}
                    assert all(len(seq) == n for seq in scores.values())
                    for m in sorted(METHODS):
                        bill, alloc = accounting(m, width, n, pairs, len(src))
                        key = split, label, m
                        assert schedules.setdefault(key, bill) == bill == saved["cost"][m]
                        assert len(saved["decisions"][m]) == n
                        for pos, index in enumerate(test):
                            parent = ids[index]
                            order = tied_order(env, parent, width)
                            row = scores[TRIAL.get(m, m)][pos]
                            first = table[a][parent]
                            j = select(row, order, alloc[pos], first.__getitem__)
                            assert j == saved["decisions"][m][pos], (split, a, fold, label, m, parent)
                            output[split, a, label, m, parent] = (fold, j, None if m in TRIAL else row)
    assert len(output) == len(ids) * 2 * len(PRIORITY) * len(BUDGETS) * len(METHODS)
    return output, schedules


def evaluate(env, selected, ids, width):
    retest = success_rates(env, "retest", ids, width)
    obs = defaultdict(Counter)
    with (ROOT / f"{env}-choices.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            split, a, label, m, parent = (row[k] for k in ("holdout", "model", "k", "method", "parent"))
            fold, j, pred = selected.pop((split, a, label, m, parent))
            assert (fold, j) == (int(row["fold"]), int(row["j"]))
            y = retest[a][parent]
            wins = 8 * y[j]
            measures = dict(
                success=y[j], deviation=abs(y[j] - 0.5), moderate=int(2 <= wins <= 6), zero=int(wins == 0)
            )
            assert wins == int(row["retest_wins"])
            assert all(measures[k] == float(row[k]) for k in ("deviation", "moderate"))
            if pred is not None:
                residuals = [x - value for x, value in zip(pred, y, strict=True)]
                measures["prediction_mae"] = fsum(map(abs, residuals)) / len(y)
                measures["prediction_mse"] = fsum(v * v for v in residuals) / len(y)
            for target in (a, "macro"):
                scores = obs[split, target, label, m]
                scores["size"] += 1
                scores.update(measures)
    assert not selected
    return {key: {k: v / s["size"] for k, v in s.items() if k != "size"} for key, s in obs.items()}


def compare(env, scores, schedules):
    pending = {(key, metric) for key, values in scores.items() for metric in values}
    n = len(pending)
    with (ROOT / f"{env}-summary.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = split, a, label, m = tuple(row[k] for k in ("holdout", "model", "k", "method"))
            metric = row["metric"]
            pending.remove((key, metric))
            point = scores[key][metric]
            assert abs(float(row["point"]) - point) < 5.1e-11
            for ref in ("tte", "structural"):
                diff = scores[split, a, label, ref][metric] - point
                assert abs(float(row[ref + "_minus"]) - diff) < 5.1e-11
            for category, count in schedules[split, label, m].items():
                assert int(row[category]) == count
    assert not pending
    return n


def verify(env, size, width):
    lock = load(f"{env}-lock.json")
    assert lock["seed"] == 20261230
    assert lock["menus"] == fingerprint(load(f"{env}-menus.json.gz"))
    spec = load(f"{env}-split.json")
    assert lock["split"] == fingerprint(spec)
    groups = spec["groups"]
    assert len(groups) == 5 and all(len(g) == size // 5 for g in groups)
    ids = sum(groups, [])
    assert len(set(ids)) == size
    if env == "alf":
        floors = {}
        for k, group in enumerate(groups):
            for i in group:
                floor = i.split("/")[1].split("-")[-1]
                assert floors.setdefault(floor, k) == k
        assert len(floors) == 27
    frozen = load(f"{env}-predictions.json.gz")
    assert fingerprint(frozen) == lock["predictions"]
    assert lock["budgets"] == list(BUDGETS) and set(lock["methods"]) == METHODS
    selected, bills = decisions(env, ids, width, frozen)
    total = len(selected)
    stats = evaluate(env, selected, ids, width)
    points = compare(env, stats, bills)
    print(
        f"{env}: {total:,} decisions, {len(bills):,} cost schedules, {points:,} estimates and both paired differences verified"
    )
    return total, points


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain active.")
    counts = [verify("web", 200, 20), verify("alf", 100, 10)]
    assert counts == [(252000, 8260), (126000, 8260)]
