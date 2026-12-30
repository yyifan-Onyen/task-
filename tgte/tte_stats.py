"""Paired parent-level intervals and response-transfer diagnostics for complete TTE panels."""

import argparse
import itertools
from functools import lru_cache

import numpy as np
from scipy.stats import rankdata

from tgte.core import read, write
from tgte.tte_panel import ALIASES, Panel
from tgte.tte_pool import SEED, R

REPS = 10_000


@lru_cache(maxsize=4)
def bootstrap(n):
    """Row zero gives the observed estimate. Each other row is one paired cluster draw."""
    sample = np.random.default_rng(SEED).integers(n, size=(REPS, n))
    out = np.empty((REPS + 1, n))
    out[0] = 1
    for i, ids in enumerate(sample):
        out[i + 1] = np.bincount(ids, minlength=n)
    return out / n


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan, float), where=b > 0)


def interval(draws):
    if not np.isfinite(draws[0]):
        return None
    good = np.isfinite(draws[1:])
    if not np.any(good):
        return None
    stats = dict(point=float(draws[0]), ci95=np.quantile(draws[1:][good], [0.025, 0.975]).tolist())
    if not np.all(good):
        stats["undefined_draws"] = int(np.sum(~good))
    return stats


def average(values):
    return interval(bootstrap(len(values)) @ values)


def corr(x, y, keep=None):
    """Pearson correlation of retained pairs. Resample whole parents with all of their edits."""
    x, y = np.broadcast_arrays(x, y)
    keep = np.ones_like(x) if keep is None else np.broadcast_to(keep, x.shape)
    m = np.stack([keep, x * keep, y * keep, x * x * keep, y * y * keep, x * y * keep], axis=-1).mean(axis=1)
    n, sx, sy, sxx, syy, sxy = (bootstrap(len(x)) @ m).T
    vx, vy = n * sxx - sx * sx, n * syy - sy * sy
    denom = np.sqrt(np.where(vx > 1e-12, vx, 0) * np.where(vy > 1e-12, vy, 0))
    return np.clip(ratio(n * sxy - sx * sy, np.where(denom > 1e-10, denom, 0)), -1, 1)


def within(x, y):
    # Average ranks handle tied eight-trial outcomes. A constant side is undefined.
    a, b = [rankdata(t, axis=1) for t in (x, y)]
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    values = ratio((a * b).sum(1), np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    w = bootstrap(len(values))
    valid = np.isfinite(values)
    draws = ratio(w @ np.nan_to_num(values), w @ valid.astype(float))
    return draws, int(valid.sum())


def macro(rows):
    x = np.stack(rows)
    valid = np.isfinite(x)
    return interval(ratio(np.nansum(x, axis=0), valid.sum(axis=0)))


def pairwise(originals, edits):
    observed = {}
    groups = {"all": [], "family": [], "across": []}
    pairs = {}
    for a, b in itertools.combinations(range(len(ALIASES)), 2):
        an, bn = ALIASES[a], ALIASES[b]
        key = an + "-" + bn
        groups["all"].append(key)
        groups["family" if an[0] == bn[0] else "across"].append(key)
        x, y = edits[a], edits[b]
        p, q = originals[a], originals[b]
        dx, dy = p - x, q - y
        order, variable = within(x, y)
        row = dict(
            base=corr(p, q),
            absolute=corr(x, y),
            delta=corr(dx, dy),
            rank=order,
            within_centered=corr(x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)),
            both_zero=bootstrap(len(p)) @ ((x == 0) & (y == 0)).mean(1),
        )
        row["gap"] = row["delta"] - row["absolute"]
        counts = dict(variable=variable, tied_parents=len(x) - variable)
        subsets = {
            "supported_base": (p >= 0.5) & (q >= 0.5),
            "drop_both_zero": (x + y) > 0,
            "both_positive": (x > 0) & (y > 0),
            "matched_base": p == q,
        }
        for name, mask in subsets.items():
            counts[name] = int(np.broadcast_to(mask, x.shape).sum())
            row[name + "_absolute"] = corr(x, y, mask)
            row[name + "_delta"] = corr(dx, dy, mask)
            row[name + "_gap"] = row[name + "_delta"] - row[name + "_absolute"]
        # Within-parent permutations preserve the two marginals. The expected covariance
        # is that of the parent means. Only the denominator differs for delta and level.
        centered_product = ((x - x.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).mean(1)
        row["within_covariance"] = bootstrap(len(x)) @ centered_product
        for label, u, v in [("absolute", x, y), ("delta", dx, dy)]:
            mu = u.mean(axis=1)
            mv = v.mean(axis=1)
            moments = np.stack([mu, mv, (u * u).mean(1), (v * v).mean(1), mu * mv], axis=1)
            u1, v1, u2, v2, uv = (bootstrap(len(x)) @ moments).T
            sd = np.sqrt(np.maximum(0, u2 - u1 * u1) * np.maximum(0, v2 - v1 * v1))
            row["shuffle_" + label] = ratio(uv - u1 * v1, sd)
            row["aligned_gain_" + label] = row[label] - row["shuffle_" + label]
        pairs[key] = dict(counts=counts, **{m: interval(z) for m, z in row.items()})
        observed[key] = row
    averages = {
        group: {m: macro([observed[j][m] for j in keys]) for m in observed[keys[0]]}
        for group, keys in groups.items()
    }
    return dict(pairs=pairs, average=averages)


def baseline(panel):
    base = panel.trials("base").mean(-1)[..., 0]
    raw = read(R / f"{panel.env}-base.json")["policies"]
    results = {}
    for alias, b in zip(ALIASES, base, strict=True):
        cost = raw[alias]["cost"]
        results[alias] = dict(
            success=average(b),
            all_wrong=int((b == 0).sum()),
            all_correct=int((b == 1).sum()),
            timeouts=cost["timeouts"],
            other_failures=cost["episodes"] - cost["wins"] - cost["timeouts"],
            mean_actions=cost["actions"] / cost["episodes"],
        )
    write(R / f"{panel.env}-base-results.json", results)
    return results


def by_model(p, y):
    result = {}
    for alias, b, t in zip(ALIASES, p, y, strict=True):
        result[alias] = dict(
            base=average(b[:, 0]),
            edited=average(t.mean(1)),
            delta=average((b - t).mean(1)),
            base_histogram=np.bincount(np.rint(b.ravel() * 8).astype(int), minlength=9).tolist(),
            edit_histogram=np.bincount(np.rint(t.ravel() * 8).astype(int), minlength=9).tolist(),
            all_wrong=average((t == 0).mean(1)),
            all_correct=average((t == 1).mean(1)),
            moderate=average(((t >= 0.25) & (t <= 0.75)).mean(1)),
            no_moderate=int(np.sum(~((t >= 0.25) & (t <= 0.75)).any(1))),
            floor=int(np.sum(np.max(t, axis=1) == 0)),
            easier=average((t > b).mean(1)),
            harder=average((t < b).mean(1)),
        )
    return result


def repeatability(p, y, q, z):
    out = {}
    for a, alias in enumerate(ALIASES):
        diagnostics = {}
        for label, x1, x2 in [
            ("base", p[a], q[a]),
            ("absolute", y[a], z[a]),
            ("delta", p[a] - y[a], q[a] - z[a]),
        ]:
            diagnostics[label] = dict(
                correlation=interval(corr(x1, x2)), mae=average(np.abs(x1 - x2).mean(1))
            )
        ranks, count = within(y[a], z[a])
        diagnostics["rank"] = dict(defined=count, statistic=interval(ranks))
        diagnostics["moderate_flip"] = average(
            (((y[a] >= 0.25) & (y[a] <= 0.75)) != ((z[a] >= 0.25) & (z[a] <= 0.75))).mean(1)
        )
        out[alias] = diagnostics
    return out


def describe(panel, retested):
    bt, et = panel.trials("base"), panel.trials("table")
    b, y = bt.mean(-1), et.mean(-1)
    out = dict(models=by_model(b, y), first=pairwise(b, y))
    halves = [
        pairwise(bt[..., s].mean(-1), et[..., s].mean(-1))["average"] for s in (slice(4), slice(4, None))
    ]
    out["half_samples"] = halves
    out["split_half"] = repeatability(
        bt[..., :4].mean(-1), et[..., :4].mean(-1), bt[..., 4:].mean(-1), et[..., 4:].mean(-1)
    )
    if retested:
        rb = panel.trials("rebase").mean(-1)
        ry = panel.trials("retest").mean(-1)
        out["second"] = pairwise(rb, ry)
        out["sixteen"] = pairwise((b + rb) / 2, (y + ry) / 2)
        out["repeatability"] = repeatability(b, y, rb, ry)
    file = R / f"{panel.env}-{'transfer' if retested else 'first-transfer'}.json"
    write(file, out)
    print(file, out["first"]["average"]["all"]["gap"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    p.add_argument("--initial", action="store_true")
    p.add_argument("--base", action="store_true")
    args = p.parse_args()
    panel = Panel.open(args.env)
    baseline(panel)
    if not args.base:
        describe(panel, not args.initial)
