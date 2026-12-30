"""Reproduce the fixed LGTE pilot comparison from two portable feature archives.

No access to a model or the WebShop catalog is needed for this analysis.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from tgte.core import write
from tgte.latent_check import ALPHAS, folds
from tgte.lgte_screen import POLICIES, RESULT, SEED

WEIGHTS = (0.3, 1, 3)
SHUFFLES = tuple(range(7, 27))


def shuffled_indices(idx, kinds, rng):
    """Shuffle unique atoms within field and fold partition. Reused atoms stay identical."""
    result = idx.copy()
    active = np.unique(idx[idx >= 0])
    mapping = np.arange(len(kinds))
    for k in np.unique(kinds):
        at = active[kinds[active] == k]
        mapping[at] = rng.permutation(at)
    valid = idx >= 0
    result[valid] = mapping[idx[valid]]
    return result


def compose(data, train, test, rng):
    """An atom belongs to exactly one parent, so disjoint parents have disjoint atoms."""
    rows = []
    for split in (train, test):
        atoms = data["indices"][split]
        if rng is not None:
            atoms = shuffled_indices(atoms, data["fields"], rng)
        out = data["directions"][atoms[:, 0]].copy()
        pair = atoms[:, 1] >= 0
        out[pair] += data["directions"][atoms[pair, 1]]
        rows.append(out)
    return np.concatenate(rows)


def gram(x, n):
    """Center and scale only using the first n rows, which are the training fold."""
    x = x.astype(np.float64, copy=False)
    sd = x[:n].std(0)
    keep = sd > 1e-10
    z = (x[:, keep] - x[:n].mean(0)[keep]) / sd[keep]
    return (z @ z[:n].T) / z.shape[1]


def ridge(K, y, alpha):
    """Dual ridge. The centered features give an unpenalized intercept."""
    n = len(y)
    reg = K[:n].copy()
    reg.flat[:: n + 1] += alpha
    return y.mean() + K[n:] @ cho_solve(
        cho_factor(reg, check_finite=False), y - y.mean(), check_finite=False
    )


def kernels(data, train, test, model, rng):
    n = int(train.sum())
    z = data["simple"]
    simple = gram(np.concatenate((z[train], z[test])), n)
    if model == "simple":
        return {0: simple}
    latent = gram(compose(data, train, test, rng), n)
    return {w: simple + w * latent for w in WEIGHTS}


def estimate(data, model):
    y, groups = data["y"], data["groups"]
    pred = np.zeros((5, len(y)))
    rng = np.random.default_rng(model) if isinstance(model, int) else None
    selected = []
    for seed in range(5):
        used = np.zeros(len(y), int)
        for test in folds(groups, 8, seed):
            outer = ~test
            losses = {}
            for part in folds(groups[outer], 5, seed + 99):
                val = np.isin(groups, groups[outer][part])
                train = outer & ~val
                assert not (val & test).any()
                for w, K in kernels(data, train, val, model, rng).items():
                    for a in ALPHAS:
                        err = y[val] - ridge(K, y[train], a)
                        losses[w, a] = losses.get((w, a), 0.0) + float(err @ err)
            w, a = min(losses, key=losses.get)
            selected.append([w, a])
            K = kernels(data, outer, test, model, rng)[w]
            pred[seed, test] = ridge(K, y[outer], a)
            used[test] += 1
        assert np.all(used == 1)
    return pred.mean(0), selected


def job(pair):
    policy, model = pair
    with np.load(RESULT / f"features-{policy}.npz") as f:
        data = dict(f)
    assert data["y"].shape == (480,) and len(np.unique(data["groups"])) == 120
    pred, params = estimate(data, model)
    return policy, model, pred, params


def score(y, preds, groups):
    """Paired bootstrap of locked OOF predictions. Recompute the denominator in every draw."""
    ids, inv = np.unique(groups, return_inverse=True)
    by_id = np.stack([np.flatnonzero(inv == i) for i in range(len(ids))])
    rng = np.random.default_rng(SEED)
    counts = np.zeros((10001, len(ids)), dtype=float)
    counts[0] = 1
    sample = rng.integers(len(ids), size=(10000, len(ids)))
    np.add.at(counts[1:], (np.arange(len(sample))[:, None], sample), 1)
    target = y[by_id]
    sst = counts @ (target**2).sum(1) - (counts @ target.sum(1)) ** 2 / len(y)
    residual = ((preds - y) ** 2)[:, by_id].sum(2)
    return 1 - counts @ residual.T / sst[:, None]


def describe(scores):
    plain, latent = scores[:, 0], scores[:, 1]
    gains = latent - plain
    null = scores[0, 2:]
    return dict(
        simple=float(plain[0]),
        latent=float(latent[0]),
        gain=float(gains[0]),
        ci95=np.quantile(gains[1:], [0.025, 0.975]).tolist(),
        permuted=float(null.mean()),
        permuted_range=[float(null.min()), float(null.max())],
        permuted_runs=null.tolist(),
        above_permutations=int((latent[0] > null).sum()),
    )


def decision(summary):
    criteria = dict(
        gain_at_least_005=summary["gain"] >= 0.05,
        ci_above_zero=summary["ci95"][0] > 0,
        beats_permuted=summary["latent"] > summary["permuted"],
    )
    return dict(criteria=criteria, proceed=all(criteria.values()))


def analyze(workers):
    models = ["simple", "latent", *SHUFFLES]
    jobs = [(p, m) for p in POLICIES for m in models]
    pred, params, stats, rows, effects = {}, {}, {}, [], []
    with ProcessPoolExecutor(workers) as pool:
        for p, m, q, s in pool.map(job, jobs):
            pred[p, m] = q
            params[f"{p}/{m}"] = s
            print(p, m, "done", flush=True)
    prev = None
    for p in POLICIES:
        with np.load(RESULT / f"features-{p}.npz") as f:
            y, groups = f["y"], f["groups"]
        if prev is not None:
            assert np.array_equal(prev, groups)
        prev = groups
        predictions = np.stack([pred[p, m] for m in models])
        assert np.all(np.isfinite(predictions))
        scores = score(y, predictions, groups)
        stats[p] = describe(scores)
        effects.append(scores)
        for i, g in enumerate(groups):
            rows.append([p, g, i % 4 + 1, y[i], *predictions[:, i]])
    stats["mean"] = describe(np.mean(effects, axis=0))
    stats.update(decision(stats["mean"]))
    print(stats)
    with (RESULT / "oof.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["policy", "task", "variant", "observed", "simple", "latent", *[f"null_{i}" for i in SHUFFLES]]
        )
        writer.writerows(rows)
    write(RESULT / "cv-parameters.json", params)
    write(RESULT / "gate.json", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    analyze(p.parse_args().workers)
