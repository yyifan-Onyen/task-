"""Post-hoc RQ1 diagnostic. Split fixed forecasts' losses by observed retest zeros.

Both parts have the full denominator. No filtering, model fitting or selection
takes place. The all-zero forecast provides a reference for the effect of many
eight-episode failures on absolute error. It cannot rank any edits.
"""

import argparse

import numpy as np

from tgte.core import read, write
from tgte.tte_panel import ALIASES, SPLITS, Panel
from tgte.tte_pool import R
from tgte.tte_results import PRIMARY, open_frozen, test_predictions
from tgte.tte_stats import bootstrap, interval

FORECASTS = ("tte", "structural", "absolute", "shared", "irt", "target", "target_delta")


def decompose(y, forecasts):
    """Inputs have model, parent and edit axes. Keep all models together within parent."""
    if y.ndim != 3 or "zero" in forecasts or "tte" not in forecasts:
        raise ValueError("Provide a model by parent by edit panel and a TTE forecast")
    if not ((y >= 0) & (y <= 1)).all():
        raise ValueError("Invalid retest score")
    pred = {"zero": np.zeros_like(y), **forecasts}
    if any(p.shape != y.shape or not ((p >= 0) & (p <= 1)).all() for p in pred.values()):
        raise ValueError("Forecasts must be probabilities aligned with all retest cells")
    w = bootstrap(y.shape[1])
    zero = y == 0
    out = {
        "cells": int(y.size),
        "zero_cells": int(zero.sum()),
        "zero_fraction": interval(w @ zero.mean((0, 2))),
        "forecasts": {},
    }
    values = np.stack(list(pred.values()), axis=-1)
    error = np.abs(values - y[..., None])
    contributions = {
        "mae": error,
        "mae_zero_part": error * zero[..., None],
        "mae_positive_part": error * ~zero[..., None],
        "mse": error**2,
    }
    draws = {k: w @ v.mean((0, 2)) for k, v in contributions.items()}
    np.testing.assert_allclose(
        draws["mae_zero_part"] + draws["mae_positive_part"], draws["mae"], atol=1e-12
    )
    main = list(pred).index("tte")
    for j, method in enumerate(pred):
        out["forecasts"][method] = {
            **{metric: interval(d[:, j]) for metric, d in draws.items()},
            "tte_minus": {metric: interval(d[:, main] - d[:, j]) for metric, d in draws.items()},
        }
    return out


def report(panel):
    frozen = open_frozen(panel)
    y = panel.trials("retest").mean(-1)
    official = read(R / f"{panel.env}-results.json")
    out = dict(
        primary=PRIMARY, post_hoc=True, partition="observed retest wins = 0 vs 1 to 8, full denominator"
    )
    for split in SPLITS:
        predictions = {
            m: np.stack([test_predictions(frozen[split], a, PRIMARY, m) for a in ALIASES])
            for m in FORECASTS
        }
        out[split] = {}
        for j, a in enumerate([*ALIASES, "macro"]):
            select = slice(None) if a == "macro" else slice(j, j + 1)
            row = decompose(y[select], {m: p[select] for m, p in predictions.items()})
            published = official[split]["budgets"][str(PRIMARY)][a]
            for m in FORECASTS:
                for metric in ("mae", "mse"):
                    for stat in ("point", "ci95"):
                        np.testing.assert_allclose(
                            row["forecasts"][m][metric][stat],
                            published[m]["prediction_" + metric][stat],
                            atol=1e-12,
                            rtol=0,
                        )
            out[split][a] = row
    write(R / f"{panel.env}-reference.json", out)
    print(panel.env, out["family"]["macro"]["forecasts"]["zero"]["mae"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    report(Panel.open(p.parse_args().env))
