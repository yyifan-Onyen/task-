"""Independent RQ1 audit from the eight-trial bit masks. Only NumPy is required.

Use counts for correlations, pairwise signs for tied ranks, and differences
between every pair of edits for repeatable variation. No analysis modules or
fitted predictors are imported. The release bootstrap samples whole parents.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results/tte"
AGENTS = ("q4", "q8", "l3", "l8", "g4", "g12")


def load(env, suffix):
    return json.loads((ROOT / f"{env}-{suffix}.json").read_text())


def responses(env, part, ids):
    source = load(env, part)["policies"]
    assert set(AGENTS) == set(source)
    raw = []
    for agent in AGENTS:
        scores = source[agent]["masks"]
        assert set(scores) == set(ids)
        raw.append([scores[key] for key in ids])
    masks = np.asarray(raw)
    width = 1 if part in {"base", "rebase"} else {"web": 20, "alf": 10}[env]
    assert masks.shape == (6, len(ids), width)
    assert np.issubdtype(masks.dtype, np.integer) and 0 <= masks.min() <= masks.max() <= 255
    bits = np.array([n.bit_count() for n in range(16)], dtype=np.int64)
    return bits[masks % 16], bits[masks // 16]


def resamples(n):
    rows = np.zeros((10001, n))
    rows[0] = 1
    sampled = np.random.default_rng(20261230).integers(n, size=(10000, n))
    np.add.at(rows, (np.arange(1, len(rows))[:, None], sampled), 1)
    return rows


def divide(num, den):
    return np.divide(num, den, out=np.full(np.broadcast(num, den).shape, np.nan), where=den > 0)


def pearson(rows, x, y, keep=True, shuffle=False):
    """Integer sums over retained cells avoid roundoff near constant responses."""
    selector = np.broadcast_to(keep, x.shape)
    a, b = x * selector, y * selector
    stats = [selector, a, b, a * a, b * b, a * b]
    aggregates = np.column_stack([arr.sum(1) for arr in stats])
    n, sx, sy, xx, yy, xy = (rows @ aggregates).T
    denom = np.sqrt((n * xx - sx**2) * (n * yy - sy**2))
    if shuffle:
        # The conditional expectation of the sum of products under an
        # independent permutation inside each complete menu.
        assert selector.all()
        xy = (rows @ (x.sum(1) * y.sum(1))) / x.shape[1]
    return divide(n * xy - sx * sy, denom)


def signed_ranks(x):
    """Wins minus losses equal twice the centered midrank, even with ties."""
    return np.sign(x[:, :, None] - x[:, None, :]).sum(-1)


def rank_stats(rows, x, y):
    a, b = signed_ranks(x), signed_ranks(y)
    ss = (a * a).sum(1) * (b * b).sum(1)
    ok = ss > 0
    values = (a[ok] * b[ok]).sum(1) / np.sqrt(ss[ok])
    used = rows[:, ok]
    return int(ok.sum()), divide(used @ values, used.sum(1))


def pair(rows, p, q, x, y, trials):
    dx, dy = p - x, q - y
    width = x.shape[1]
    a = x * width - x.sum(1, keepdims=True)
    b = y * width - y.sum(1, keepdims=True)
    assert np.array_equal(a, dx.sum(1, keepdims=True) - width * dx)
    assert np.array_equal(b, dy.sum(1, keepdims=True) - width * dy)
    assert np.array_equal(signed_ranks(x), -signed_ranks(dx))
    assert np.array_equal(signed_ranks(y), -signed_ranks(dy))
    variable, rank = rank_stats(rows, x, y)
    counts = dict(variable=variable, tied_parents=len(x) - variable)
    block = dict(
        base=pearson(rows, p, q),
        rank=rank,
        both_zero=rows @ ((x == 0) & (y == 0)).sum(1) / x.size,
        within_centered=pearson(rows, a, b),
        within_covariance=rows @ (a * b).sum(1) / (x.size * (width * trials) ** 2),
    )
    filters = {
        "": True,
        "supported_base": (2 * p >= trials) & (2 * q >= trials),
        "drop_both_zero": (x != 0) | (y != 0),
        "both_positive": (x != 0) & (y != 0),
        "matched_base": p == q,
    }
    for key, keep in filters.items():
        name = key + "_" if key else ""
        if key:
            counts[key] = int(np.broadcast_to(keep, x.shape).sum())
        block[name + "absolute"] = pearson(rows, x, y, keep)
        block[name + "delta"] = pearson(rows, dx, dy, keep)
        block[name + "gap"] = block[name + "delta"] - block[name + "absolute"]
    for k, u, v in (("absolute", x, y), ("delta", dx, dy)):
        block["shuffle_" + k] = pearson(rows, u, v, shuffle=True)
        block["aligned_gain_" + k] = block[k] - block["shuffle_" + k]
    return dict(counts=counts, **block)


def comparisons(rows, base, edited, trials):
    pairs = {}
    groups = dict(all=[], family=[], across=[])
    for i, j in combinations(range(len(AGENTS)), 2):
        a, b = AGENTS[i], AGENTS[j]
        stats = pair(rows, base[i], base[j], edited[i], edited[j], trials)
        pairs[f"{a}-{b}"] = stats
        groups["all"].append(stats)
        groups["family" if a[0] == b[0] else "across"].append(stats)
    averages = {}
    for group, records in groups.items():
        averages[group] = {}
        for key in records[0].keys() - {"counts"}:
            values = np.stack([r[key] for r in records])
            averages[group][key] = divide(np.nansum(values, axis=0), np.isfinite(values).sum(axis=0))
    return dict(pairs=pairs, average=averages)


def consistency(rows, first, second, trials):
    out = {}
    for agent, p, x, q, y in zip(AGENTS, *first, *second, strict=True):
        defined, r = rank_stats(rows, x, y)
        hits = [abs(2 * s - trials) <= trials // 2 for s in (x, y)]
        result = dict(
            rank=dict(defined=defined, statistic=r),
            moderate_flip=rows @ (hits[0] != hits[1]).sum(1) / x.size,
        )
        for name, a, b in [("base", p, q), ("absolute", x, y), ("delta", p - x, q - y)]:
            result[name] = dict(
                correlation=pearson(rows, a, b), mae=rows @ abs(a - b).sum(1) / (a.size * trials)
            )
        out[agent] = result
    return out


def model_scores(rows, base, edited):
    out = {}
    for agent, p, x in zip(AGENTS, base, edited, strict=True):
        hit = abs(x - 4) <= 2
        out[agent] = dict(
            base=rows @ p[:, 0] / (p.size * 8),
            edited=rows @ x.sum(1) / (x.size * 8),
            delta=rows @ (p - x).sum(1) / (x.size * 8),
            base_histogram=np.bincount(p.ravel(), minlength=9).tolist(),
            edit_histogram=np.bincount(x.ravel(), minlength=9).tolist(),
            no_moderate=int((~hit.any(axis=1)).sum()),
            floor=int((~x.any(axis=1)).sum()),
            **{
                name: rows @ mask.sum(1) / x.size
                for name, mask in (
                    ("moderate", hit),
                    ("all_wrong", x == 0),
                    ("all_correct", x == 8),
                    ("easier", x > p),
                    ("harder", x < p),
                )
            },
        )
    return out


def variation(rows, first, second):
    """E[(x_i - x_j)(y_i - y_j)] / 2 is covariance for two iid uniform edits."""

    def difference(x):
        return (x[..., :, None] - x[..., None, :]) / 8

    def mean_product(a, b):
        return rows @ (a * b).mean(axis=(0, 2, 3)) / (2 * rows.shape[1])

    a, b = difference(first), difference(second)
    shared = mean_product(a.mean(0, keepdims=True), b.mean(0, keepdims=True))
    # The six source rows are ordered in pairs of siblings.
    families = [v.reshape(3, 2, *v.shape[1:]).mean(1) for v in (a, b)]
    grouped = mean_product(*families)
    total = mean_product(a, b)
    signal = dict(shared=shared, family=grouped - shared, individual=total - grouped, total=total)
    noise = mean_product(a - b, a - b) / 2
    observed = (mean_product(a, a) + mean_product(b, b)) / 2
    return dict(
        signal=signal,
        fraction={k: divide(v, total) for k, v in signal.items() if k != "total"},
        noise=noise,
        observed=observed,
        fraction_noise=divide(noise, observed),
    )


def verify_tree(expected, rebuilt, path):
    """Match every leaf, including non-estimable correlations and dropped draws."""
    if isinstance(rebuilt, dict):
        assert expected.keys() == rebuilt.keys(), (path, expected.keys() ^ rebuilt.keys())
        return sum(verify_tree(expected[k], r, f"{path}.{k}") for k, r in rebuilt.items())
    if isinstance(rebuilt, list) and rebuilt and isinstance(rebuilt[0], dict):
        return sum(
            verify_tree(v, r, f"{path}[{i}]")
            for i, (v, r) in enumerate(zip(expected, rebuilt, strict=True))
        )
    if not isinstance(rebuilt, np.ndarray):
        assert expected == rebuilt, (path, expected, rebuilt)
        return 0
    values = rebuilt[1:]
    valid = values[np.isfinite(values)]
    if not len(valid) or not np.isfinite(rebuilt[0]):
        assert expected is None, (path, expected)
        return 0
    assert expected is not None, path
    assert expected.get("undefined_draws", 0) == len(values) - len(valid), path
    found = np.r_[rebuilt[0], np.percentile(valid, (2.5, 97.5))]
    original = np.array([expected["point"], *expected["ci95"]])
    err = np.max(abs(found - original))
    if not err <= 1e-10:
        raise AssertionError((path, found, original, err))
    return 1


def verify(env):
    ids = sum(load(env, "split")["groups"], [])
    assert len(set(ids)) == len(ids) == {"web": 200, "alf": 100}[env]
    rows = resamples(len(ids))
    raw = [responses(env, part, ids) for part in ("base", "table", "rebase", "retest")]
    first, second = [tuple(a + b for a, b in raw[j : j + 2]) for j in (0, 2)]
    pooled = tuple(a + b for a, b in zip(first, second, strict=True))
    halves = list(zip(*raw[:2], strict=True))
    reference = load(env, "transfer")
    assert set(reference) == {
        "models",
        "first",
        "second",
        "sixteen",
        "half_samples",
        "split_half",
        "repeatability",
    }
    initial = load(env, "first-transfer")
    assert initial == {k: reference[k] for k in ["models", "first", "half_samples", "split_half"]}
    count = 0
    for name, panel, n in [("first", first, 8), ("second", second, 8), ("sixteen", pooled, 16)]:
        count += verify_tree(reference[name], comparisons(rows, *panel, n), f"{env}.{name}")
    checks = [
        ("models", model_scores(rows, *first)),
        ("half_samples", [comparisons(rows, *pair, 4)["average"] for pair in halves]),
        ("split_half", consistency(rows, *halves, 4)),
        ("repeatability", consistency(rows, first, second, 8)),
    ]
    for name, data in checks:
        count += verify_tree(reference[name], data, f"{env}.{name}")
    effect = variation(rows, first[1], second[1])
    count += verify_tree(load(env, "effects")["within"], effect, f"{env}.within")
    print(
        f"{env}: 15 model pairs, {count:,} estimates and paired intervals verified, including repeatability and variance components"
    )
    return count


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain active.")
    for name in ("web", "alf"):
        verify(name)
