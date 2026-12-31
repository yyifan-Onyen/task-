"""Descriptive decomposition of choices after sealing. Never tune from retests."""

import argparse

import numpy as np

from tgte.core import N, read, write
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS, Panel
from tgte.tte_pool import R
from tgte.tte_results import PRIMARY, choices, chosen_scores, open_frozen
from tgte.tte_select import METHODS
from tgte.tte_stats import average

# These diagnostics use only the already executed methods. The main estimands
# remain absolute deviation and the proportion with 2 to 6 successes.
PAIRS = [
    ("tte", m)
    for m in (
        "shared",
        "unshared",
        "structural",
        "absolute",
        "irt",
        "target",
        "random",
        "probe_random",
        "probe_shared",
        "probe_mean",
    )
] + [
    ("probe_shared", "shared"),
    ("probe_shared", "probe_random"),
    ("structural", "structural_shared"),
    ("structural", "structural_unshared"),
    ("absolute", "mean_fit"),
]


def corrected_squared(wins, n=N):
    """Unbiased for (p - 1/2)^2 under n independent, identical Bernoulli draws.

    Equivalent to averaging the product of two distinct centered responses.
    Negative estimates are possible and must not be clipped.
    """
    assert n > 1 and np.all((wins >= 0) & (wins <= n))
    return (n * (wins / n - 0.5) ** 2 - 0.25) / (n - 1)


def paired(j1, j2, w1, w2):
    """All arrays are model by test parent. A change can yield an exact tie."""
    changed = j1 != j2
    assert np.all(w1[~changed] == w2[~changed])
    gap = (np.abs(w1 - N / 2) - np.abs(w2 - N / 2)) / N
    gain = -np.minimum(gap, 0).sum()
    loss = np.maximum(gap, 0).sum()
    assert loss - gain == gap.sum()
    return dict(
        total=gap.size,
        identical=int((~changed).sum()),
        closer=int((gap < 0).sum()),
        farther=int((gap > 0).sum()),
        changed_tied=int((changed & (gap == 0)).sum()),
        fraction_changed=average(changed.mean(0)),
        deviation_reduction=float(gain / gap.size),
        deviation_increase=float(loss / gap.size),
        deviation_difference=average(gap.mean(0)),
        corrected_squared_difference=average((corrected_squared(w1) - corrected_squared(w2)).mean(0)),
    )


def summarize(y, records, k, published):
    idx = {m: choices(records, k, m) for m in METHODS}
    wins = {m: chosen_scores(y, j) for m, j in idx.items()}
    out = {}
    for i, alias in enumerate([*ALIASES, "macro"]):
        if k != PRIMARY and alias != "macro":
            continue
        take = slice(None) if alias == "macro" else slice(i, i + 1)
        distribution = {}
        for m, table in wins.items():
            w = table[take]
            counts = np.bincount(w.ravel(), minlength=N + 1)
            assert counts.sum() == w.size
            distribution[m] = dict(
                histogram=counts.tolist(),
                corrected_squared=average(corrected_squared(w).mean(0)),
            )
        contrast = {}
        for a, b in PAIRS:
            stats = paired(idx[a][take], idx[b][take], wins[a][take], wins[b][take])
            assert stats["total"] == sum(
                stats[x] for x in ("identical", "closer", "farther", "changed_tied")
            )
            values = published[alias]
            diff = values[a]["deviation"]["point"] - values[b]["deviation"]["point"]
            assert abs(stats["deviation_difference"]["point"] - diff) < 1e-12
            if a in ("tte", "structural"):
                reference = values[b][a + "_minus"]["deviation"]
                np.testing.assert_allclose(
                    stats["deviation_difference"]["ci95"], reference["ci95"], atol=1e-12, rtol=0
                )
            contrast[a + "_minus_" + b] = stats
        out[alias] = dict(distribution=distribution, contrasts=contrast)
    return out


def report(panel):
    env = panel.env
    y = panel.trials("retest").sum(-1)
    records = open_frozen(panel)
    published = read(R / f"{env}-results.json")
    out = {
        split: {
            str(k): summarize(y, records[split], k, published[split]["budgets"][str(k)]) for k in BUDGETS
        }
        for split in SPLITS
    }
    write(R / f"{env}-decisions.json", out)
    print(env, "TTE minus shared", out["family"][str(PRIMARY)]["macro"]["contrasts"]["tte_minus_shared"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    report(Panel.open(p.parse_args().env))
