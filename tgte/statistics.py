"""Paired, stratified inference for repeated policies on the same held-out items."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from tgte.io import load, seed_for
from tgte.splits import ROOT

ANALYSIS = load(ROOT / "configs/analysis.json")


def strata_for(items):
    labels = []
    for item in items:
        key = ANALYSIS["strata"][item["env"]]
        if key == "room":
            labels.append(item["id"].split("/")[1].split("-")[-1])
        else:
            labels.append(item[key])
    return labels


def interval(samples, level=ANALYSIS["level"]):
    q = (1.0 - level) / 2.0
    return np.quantile(samples, [q, 1 - q]).tolist()


def paired_bootstrap(
    delta, strata, identifier, reps=ANALYSIS["bootstrap_repetitions"], seed=ANALYSIS["bootstrap_seed"]
):
    """Fixed-stratum paired draw. Share task resamples across all seeds.

    The same identifier for the two model sizes means both are evaluated on
    precisely the same bootstrapped task samples, including for the macro mean.
    """
    x = np.asarray(delta, dtype=np.float64)
    if x.ndim != 2 or len(strata) != x.shape[1] or not x.size or not np.isfinite(x).all():
        raise ValueError("Shape must be (paired seeds, paired tasks)")
    n_seeds, n_tasks = x.shape
    rng = np.random.default_rng(seed_for(seed, identifier, "tasks"))
    output = np.zeros((reps, n_seeds), dtype=np.float64)
    groups = defaultdict(list)
    for i, group in enumerate(strata):
        groups[group].append(i)
    for label in sorted(groups):
        indices = groups[label]
        sub = x[:, indices].T
        n = len(indices)
        # Work in blocks even for the full ScienceWorld population.
        for start in range(0, reps, 1024):
            count = min(1024, reps - start)
            draws = rng.integers(n, size=(count, n))
            output[start : start + count] += sub[draws].sum(1)
    output /= n_tasks
    rng_seeds = np.random.default_rng(seed_for(seed, "paired-training-seeds"))
    resampled = rng_seeds.integers(n_seeds, size=(reps, n_seeds))
    combined = np.take_along_axis(output, resampled, axis=1).mean(1)
    return output.mean(1), combined


def compare(first, second, strata, identifier, reps=ANALYSIS["bootstrap_repetitions"]):
    x, y = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2 or not (np.isin(x, [0, 1]).all() and np.isin(y, [0, 1]).all()):
        raise ValueError("Expected paired binary success arrays")
    delta = x - y
    task, combined = paired_bootstrap(delta, strata, identifier, reps=reps)
    loo = []
    for s in sorted(set(strata)):
        keep = np.asarray(strata) != s
        if keep.any():
            loo.append(float(delta[:, keep].mean()))
    paired = []
    for d in delta:
        wins = int(np.sum(d > 0))
        losses = int(np.sum(d < 0))
        paired.append(
            dict(
                delta=float(d.mean()),
                wins=wins,
                losses=losses,
                tied=len(d) - wins - losses,
                mcnemar_exact=float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
            )
        )
    record = dict(
        tasks=x.shape[1],
        seeds=x.shape[0],
        left=float(x.mean()),
        right=float(y.mean()),
        delta=float(delta.mean()),
        ci=interval(task),
        joint_ci=interval(combined),
        seed_range=[float(delta.mean(1).min()), float(delta.mean(1).max())],
        leave_one=[min(loo), max(loo)] if loo else None,
        paired=paired,
        positive_seeds=int((delta.mean(1) > 0).sum()),
    )
    return record, task, combined


def macro(records, draws, combined):
    if not (len(records) == len(draws) == len(combined)) or not records:
        raise ValueError("Every cell must have paired resamples")
    return dict(
        cells=len(records),
        left=float(np.mean([r["left"] for r in records])),
        right=float(np.mean([r["right"] for r in records])),
        delta=float(np.mean([r["delta"] for r in records])),
        positive_cells=sum(r["delta"] > 0 for r in records),
        ci=interval(np.mean(draws, axis=0)),
        joint_ci=interval(np.mean(combined, axis=0)),
    )


def cluster_map(env, items):
    """Additional sensitivity analysis. The primary task-level draws remain fixed."""
    if env == "sciworld":
        return ["all"] * len(items), [r["family"] for r in items]
    if env == "alfworld":
        return strata_for(items), [r["id"].split("/")[1] for r in items]
    if env != "webshop":
        raise KeyError(env)
    duplicates = load(ROOT / "configs/webshop_clusters.json")["duplicates"]
    groups = {k: g[0] for g in duplicates for k in g}
    return strata_for(items), [groups.get(t["id"], t["id"]) for t in items]


def grouped_interval(delta, strata, units, identifier, reps=ANALYSIS["bootstrap_repetitions"]):
    """Resample all trials from the same structural unit together within strata."""
    values = np.asarray(delta, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite per-task paired mean differences")
    rng = np.random.default_rng(seed_for(ANALYSIS["bootstrap_seed"], identifier, "blocks"))
    groups = defaultdict(lambda: defaultdict(list))
    for value, layer, key in zip(values, strata, units, strict=True):
        groups[layer][key].append(value)
    by_unit = {}
    output = np.zeros(reps, dtype=np.float64)
    for layer in sorted(groups):
        block = groups[layer]
        for key in block:
            if key in by_unit and by_unit[key] != layer:
                raise ValueError("A cluster crosses strata")
            by_unit[key] = layer
        totals = np.array([sum(v) for v in block.values()])
        sizes = np.array([len(v) for v in block.values()])
        n = len(sizes)
        for start in range(0, reps, 1024):
            take = min(1024, reps - start)
            pick = rng.integers(n, size=(take, n))
            layer_mean = totals[pick].sum(1) / sizes[pick].sum(1)
            output[start : start + take] += layer_mean * (sizes.sum() / len(values))
    return dict(
        blocks=len(by_unit), strata=len(groups), ci=interval(output), delta=float(values.mean())
    ), output
