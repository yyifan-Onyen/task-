"""Portable summary tables and descriptive paired comparisons of budget allocation."""

import argparse
import csv
from collections import Counter

import numpy as np

from tgte.core import read, write
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS, Panel
from tgte.tte_pool import R
from tgte.tte_results import LEVELS, choices, chosen_scores, open_frozen, outcomes
from tgte.tte_select import METHODS
from tgte.tte_stats import bootstrap, interval

# Additional descriptive contrasts. Do not select or refit methods here.
CONTRASTS = (
    ("absolute", "target"),
    ("shared", "target"),
    ("probe_shared", "probe_random"),
    ("probe_shared", "probe_mean"),
    ("probe_shared", "shared"),
    ("probe_shared", "target"),
    ("probe_shared", "absolute"),
    ("probe_mean", "source_mean"),
    ("mean_fit", "single_fit"),
    ("shared", "mean_fit"),
    ("tte", "absolute"),
)


def threshold_frequencies(estimates, costs, level):
    """Distribution of the cheapest measured grid point meeting a fixed threshold."""
    cap = int(max(costs)) + 1
    least = np.min(np.where(estimates <= level + 1e-12, np.asarray(costs)[:, None], cap), axis=0)
    counts = Counter("unreached" if i == cap else str(i) for i in least[1:])
    return dict(observed=None if least[0] == cap else int(least[0]), draws=dict(counts))


def values(v):
    return [round(f, 10) for f in (v["point"], *v["ci95"])]


def export(env, source):
    costs = list(source["family"]["budgets"]["32"]["macro"]["tte"]["cost_per_fold"])
    with (R / f"{env}-summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "holdout",
                "model",
                "k",
                "method",
                *costs,
                "metric",
                "point",
                "lo",
                "hi",
                "tte_minus",
                "tte_minus_lo",
                "tte_minus_hi",
                "structural_minus",
                "structural_minus_lo",
                "structural_minus_hi",
            ]
        )
        for s in SPLITS:
            for a in ["macro", *ALIASES]:
                for k in BUDGETS:
                    for m, result in source[s]["budgets"][str(k)][a].items():
                        amounts = [result["cost_per_fold"][key] for key in costs]
                        for metric in result["tte_minus"]:
                            writer.writerow(
                                [
                                    s,
                                    a,
                                    k,
                                    m,
                                    *amounts,
                                    metric,
                                    *values(result[metric]),
                                    *values(result["tte_minus"][metric]),
                                    *values(result["structural_minus"][metric]),
                                ]
                            )


def report(panel):
    env = panel.env
    source = read(R / f"{env}-results.json")
    export(env, source)
    records = open_frozen(panel)
    y = panel.trials("retest").mean(-1)
    w = bootstrap(len(panel.ids))
    out = {}
    for s in SPLITS:
        summary = source[s]["budgets"]
        draws = {}
        for m in METHODS:
            table = [outcomes(chosen_scores(y, choices(records[s], k, m))) for k in BUDGETS]
            draws[m] = {
                metric: np.stack([w @ t[metric].mean(0) for t in table])
                for metric in ("deviation", "moderate")
            }
        pairs = {}
        for first, second in CONTRASTS:
            pairs[first + "_minus_" + second] = {
                str(k): {
                    metric: interval(draws[first][metric][j] - draws[second][metric][j])
                    for metric in draws[first]
                }
                for j, k in enumerate(BUDGETS)
            }
        frequencies = {}
        for m in METHODS:
            grid = [summary[str(k)]["macro"][m]["cost_per_fold"]["target"] for k in BUDGETS]
            frequencies[m] = {}
            for h in LEVELS:
                name = f"{h:.2f}"
                freq = threshold_frequencies(draws[m]["deviation"], grid, h)
                expected = source[s]["frontier"]["macro"][m][name]
                assert freq["observed"] == (expected["target"] if expected else None)
                frequencies[m][name] = freq
        out[s] = dict(contrasts=pairs, thresholds=frequencies)
    write(R / f"{env}-costs.json", out)
    print(
        env,
        "probe_shared minus probe_random",
        out["family"]["contrasts"]["probe_shared_minus_probe_random"]["32"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    report(Panel.open(p.parse_args().env))
