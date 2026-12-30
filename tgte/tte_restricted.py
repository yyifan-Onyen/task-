"""Re-fit the principal comparisons using only responses purchased in a single deployment.

No remeasurement scores are used. Training receives one source row set at a time.
An independent SVD and augmented least squares replace the Gram eigendecomposition
and normal equations. All sealed predictions are read only for comparison.
"""

import argparse

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from tgte.core import N, digest, read, write
from tgte.tte_method import PENALTY, RANK, TREE, matrix
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS, Panel, ties
from tgte.tte_pool import R, load_gzip

LABELS = ("tte", "structural", "absolute")


def training(x, b, y):
    """Fit one source from its training parents and no other score."""
    f = x.reshape(y.size, -1)
    original = np.repeat(b, y.shape[1])
    features = np.column_stack((original, f))
    delta = original - y.ravel()
    models = {
        m: HistGradientBoostingRegressor(**TREE).fit(
            f if m == "structural" else features, y.ravel() if m == "absolute" else delta
        )
        for m in LABELS
    }
    return features, models


def learn(source, label):
    reference = np.concatenate([features for features, _ in source])
    if label == "structural":
        reference = source[0][0][:, 1:]

    def values(x):
        return np.column_stack([models[label].predict(x) for _, models in source])

    r = values(reference)
    _, _, axes = np.linalg.svd(r - r.mean(1, keepdims=True), full_matrices=False)
    rotation = axes[:RANK].T / np.sqrt(len(source))

    def predict(x, b, measured, nt):
        z = x if label == "structural" else np.column_stack((b, x))
        estimates = values(z)
        g = estimates.mean(1)
        v = (estimates - g[:, None]) @ rotation
        y = measured if label == "absolute" else b[nt:] - measured
        mtx = np.vstack((v[nt:], np.eye(RANK) * np.sqrt(PENALTY)))
        response = np.r_[y - g[nt:], np.zeros(RANK)]
        coords = np.linalg.lstsq(mtx, response, rcond=None)[0]
        fitted = g[:nt] + v[:nt] @ coords
        return np.clip(fitted if label == "absolute" else b[:nt] - fitted, 0, 1)

    return predict


def audit(panel):
    env = panel.env
    x = matrix(panel)
    width = panel.width
    base = read(R / f"{env}-base.json")["policies"]
    table = read(R / f"{env}-table.json")["policies"]
    locked = load_gzip(R / f"{env}-predictions.json.gz")
    value = digest(locked)
    assert read(R / f"{env}-lock.json")["predictions"] == value

    def score(data, a, i, j):
        return data[a]["masks"][panel.ids[i]][j].bit_count() / N

    max_error = 0.0
    numeric_ties = 0
    decisions = 0
    predictions = 0
    deployments = 0
    for fold in range(5):
        train, _, test = panel.partition(fold)
        nt = len(test) * width
        menu_x = x[test].reshape(nt, -1)
        cache = {}
        for holdout in SPLITS:
            for a in ALIASES:
                record = locked[holdout][a][fold]
                src = record["sources"]
                expected = [s for s in ALIASES if (s != a if holdout == "agent" else s[0] != a[0])]
                assert sorted(src) == sorted(expected)
                for s in src:
                    if s in cache:
                        continue
                    b = np.array([score(base, s, i, 0) for i in train])
                    y = np.array([[score(table, s, i, j) for j in range(width)] for i in train])
                    cache[s] = training(x[train], b, y)
                learned = {m: learn([cache[s] for s in src], m) for m in LABELS}
                for k in BUDGETS:
                    setting = record["budgets"][str(k)]
                    parents, edits = panel.calibration(fold)[:k].T
                    # Build a separate target cache containing no other rows at this budget.
                    paid = {i: score(base, a, i, 0) for i in set(test) | set(parents)}
                    labels = np.array([score(table, a, i, j) for i, j in zip(parents, edits, strict=True)])
                    assert N * (len(paid) + len(labels)) == setting["cost"]["tte"]["target"]
                    inputs = np.vstack((menu_x, x[parents, edits]))
                    original = np.r_[np.repeat([paid[i] for i in test], width), [paid[i] for i in parents]]
                    for m, model in learned.items():
                        actual = model(inputs, original, labels, nt).reshape(-1, width)
                        expected = np.asarray(setting["predicted"][m])
                        max_error = max(max_error, float(np.max(abs(actual - expected))))
                        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
                        for i, j, row, saved in zip(
                            test, setting["decisions"][m], actual, expected, strict=True
                        ):
                            dist = abs(row - 0.5)
                            assert dist[j] <= dist.min() + 1e-10
                            ranking = ties(env, panel.ids[i], width)
                            assert j == ranking[np.argmin(abs(saved[ranking] - 0.5))]
                            numeric_ties += int(j != ranking[np.argmin(dist[ranking])])
                            decisions += 1
                        predictions += actual.size
                    deployments += 1
        print(env, "reconstructed fold", fold, flush=True)
    return dict(
        predictions_sha256=value,
        models=list(LABELS),
        deployments=deployments,
        checked_choices=decisions,
        checked_scores=predictions,
        different_index_within_tolerance=numeric_ties,
        max_absolute_error=max_error,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    env = p.parse_args().env
    result = audit(Panel.open(env))
    print(result)
    write(R / f"{env}-restricted.json", result)
