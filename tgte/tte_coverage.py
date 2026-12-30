"""Exploratory coverage diagnostics. Never condition training or selection on a retest."""

import argparse

import numpy as np

from tgte.core import read, write
from tgte.tte_panel import ALIASES, SPLITS, Panel
from tgte.tte_pool import R
from tgte.tte_results import PRIMARY, metrics, open_frozen, outcomes
from tgte.tte_stats import bootstrap, interval, ratio


def availability(x, y):
    # Axes are model, parent and edit. All indicators here refer to observed menus.
    first, second = outcomes(x), outcomes(y)
    empty1, empty2 = [t.max(-1) == 0 for t in (x, y)]
    miss1, miss2 = [r["moderate"].max(-1) == 0 for r in (first, second)]
    return dict(
        first_all_wrong=empty1,
        retest_all_wrong=empty2,
        both_all_wrong=empty1 & empty2,
        first_no_moderate=miss1,
        retest_no_moderate=miss2,
        both_no_moderate=miss1 & miss2,
        observed_min_deviation=second["deviation"].min(-1),
    )


def strata(original):
    out = {
        "all": np.ones_like(original, bool),
        "zero": original == 0,
        "one_to_three": (original > 0) & (original < 0.5),
        "four_to_eight": original >= 0.5,
    }
    assert np.all(sum(v for k, v in out.items() if k != "all") == 1)
    return out


def pooled(mask, values):
    """Resample parents, retaining all model-parent pairs with the specified initial score."""
    n = mask.sum(0)
    if n.sum() == 0:
        return None
    w = bootstrap(mask.shape[1])
    num = np.stack([(mask * v).sum(0) for v in values.values()], axis=-1)
    estimates = ratio(w @ num, (w @ n)[:, None])
    return dict(
        parents=int((n > 0).sum()),
        pairs=int(n.sum()),
        by_model=dict(zip(ALIASES, mask.sum(1).tolist(), strict=True)),
        statistics={key: interval(estimates[:, i]) for i, key in enumerate(values)},
    )


def coverage(transfer):
    summary = {}
    for mode in ("first", "second", "sixteen"):
        pairs = transfer[mode]["pairs"]
        summary[mode] = {}
        for name in ("all", "across", "family"):
            keys = [
                key
                for key in pairs
                if name == "all" or (key.split("-")[0][0] == key.split("-")[1][0]) == (name == "family")
            ]
            counts = {
                field: sum(pairs[k][field] is not None for k in keys)
                for field in pairs[keys[0]]
                if field != "counts"
            }
            variables = sum(pairs[k]["counts"]["variable"] for k in keys)
            tied = sum(pairs[k]["counts"]["tied_parents"] for k in keys)
            common = [k for k in keys if pairs[k]["gap"] is not None]
            matched = {
                field: float(np.mean([pairs[k][field]["point"] for k in common])) if common else None
                for field in ("absolute", "delta", "gap")
            }
            summary[mode][name] = dict(
                model_pairs=len(keys), defined=counts, variable=variables, unrankable=tied, paired=matched
            )
    return summary


def report(panel):
    env = panel.env
    frozen = open_frozen(panel)
    first = panel.trials("table").mean(-1)
    y = panel.trials("retest").mean(-1)
    x = panel.trials("base").mean(-1)[..., 0]
    avail = availability(first, y)
    masks = strata(x)
    out = {
        "correlations": coverage(read(R / f"{env}-transfer.json")),
        "menus": {k: pooled(mask, avail) for k, mask in masks.items()},
        "models": {
            a: pooled(np.broadcast_to((np.arange(len(ALIASES)) == j)[:, None], x.shape), avail)
            for j, a in enumerate(ALIASES)
        },
    }
    for split in SPLITS:
        stats = metrics(frozen[split], PRIMARY, y)
        groups = {}
        for k, mask in masks.items():
            rows = {}
            for metric in ("deviation", "moderate", "prediction_mae"):
                raw = {m: d[metric] for m, d in stats.items() if metric in d}
                diffs = {"tte_minus_" + m: raw["tte"] - v for m, v in raw.items()}
                rows[metric] = pooled(mask, {**raw, **diffs})
            groups[k] = rows
        out[split] = groups
    write(R / f"{env}-coverage.json", out)
    print(env, "coverage", out["menus"]["all"]["statistics"]["retest_no_moderate"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("env", choices=["web", "alf"])
    report(Panel.open(parser.parse_args().env))
