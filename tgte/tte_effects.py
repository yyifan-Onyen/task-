"""Within-parent signal, independent measurement noise and edit-specific diagnostics."""

import argparse

import numpy as np

from tgte.core import write
from tgte.lete_house import unpack_edit
from tgte.tte_panel import ALIASES, SPLITS, Panel
from tgte.tte_pool import R
from tgte.tte_results import PRIMARY, open_frozen, test_predictions
from tgte.tte_stats import bootstrap, interval, macro, ratio, within

PREDICTORS = ("tte", "structural", "absolute", "shared", "irt", "target", "target_delta", "source_mean")


def center(x):
    return x - x.mean(-1, keepdims=True)


def components(response):
    """Orthogonal projection for a balanced, fixed set of two models per family."""
    centered = center(response)
    assert centered.shape[0] == len(ALIASES)
    common = np.broadcast_to(centered.mean(0), centered.shape)
    families = np.empty_like(centered)
    for family in {a[0] for a in ALIASES}:
        idx = [j for j, a in enumerate(ALIASES) if a[0] == family]
        assert len(idx) == 2
        families[idx] = centered[idx].mean(0)
    return dict(shared=common, family=families - common, individual=centered - families, total=centered)


def decomposition(first, second):
    """Cross-products remove the diagonal trial noise under independent measurements.

    The reported shares are ratios of estimates. Do not truncate negative values.
    """
    a, b = [components(y) for y in (first, second)]
    weights = bootstrap(first.shape[1])
    draws = {m: weights @ (a[m] * b[m]).mean((0, 2)) for m in a}
    np.testing.assert_allclose(
        draws["shared"] + draws["family"] + draws["individual"], draws["total"], atol=1e-12
    )
    noise = weights @ ((a["total"] - b["total"]) ** 2).mean((0, 2)) / 2
    observed = weights @ (a["total"] ** 2 + b["total"] ** 2).mean((0, 2)) / 2
    np.testing.assert_allclose(draws["total"] + noise, observed, atol=1e-12)
    return dict(
        signal={k: interval(v) for k, v in draws.items()},
        fraction={k: interval(ratio(v, draws["total"])) for k, v in draws.items() if k != "total"},
        noise=interval(noise),
        observed=interval(observed),
        fraction_noise=interval(ratio(noise, observed)),
    )


def edit_class(env, item, edit):
    if env == "web":
        return edit[0]["field"] if len(edit) == 1 else "double"
    _, dest, ops = unpack_edit(item, edit)
    if dest != unpack_edit(item, [])[1]:
        return f"change_{len(ops)}"
    return ops[0] if len(ops) == 1 else "double"


def groups(panel):
    keys = np.array(
        [[edit_class(panel.env, i, c["edit"]) for c in panel.menus[i]["choices"]] for i in panel.ids]
    )
    return {k: (keys == k) for k in sorted(np.unique(keys))}


def control(p, y):
    """Compare with the same model's constant per-parent prediction.

    The MSE gain cannot be attributed to knowing the parent mean. The cross
    term between a centered within-menu vector and any parent offset is zero.
    """
    flat = p.mean(-1, keepdims=True)
    raw = p - y
    fixed = flat - y
    centered_error = center(p) - center(y)
    loss = dict(
        mse=(raw**2).mean(-1),
        mae=abs(raw).mean(-1),
        mse_flat=(fixed**2).mean(-1),
        mae_flat=abs(fixed).mean(-1),
        mse_minus_flat=(raw**2 - fixed**2).mean(-1),
        mae_minus_flat=(abs(raw) - abs(fixed)).mean(-1),
        centered_mse=(centered_error**2).mean(-1),
        centered_mae=abs(centered_error).mean(-1),
    )
    np.testing.assert_allclose(
        loss["mse_minus_flat"], loss["centered_mse"] - (center(y) ** 2).mean(-1), atol=1e-12
    )
    ranks = [within(pa, ya) for pa, ya in zip(p, y, strict=True)]
    w = bootstrap(y.shape[1])
    out = {}
    for j, alias in enumerate([*ALIASES, "macro"]):

        def reduce(v):
            return v.mean(0) if alias == "macro" else v[j]

        vals = {metric: interval(w @ reduce(v)) for metric, v in loss.items()}
        if alias == "macro":
            vals.update(rank=macro([d for d, _ in ranks]), defined_model_parents=sum(n for _, n in ranks))
        else:
            vals.update(rank=interval(ranks[j][0]), defined_model_parents=ranks[j][1])
        out[alias] = vals
    return out


def describe_groups(panel, base, y, predictions):
    w = bootstrap(len(panel.ids))
    values = dict(delta=base - y, success=y, zero=(y == 0).astype(float))
    for m in ("tte", "absolute", "structural", "target", "irt"):
        values["mae_" + m] = abs(predictions[m] - y)
        if m != "tte":
            values["mae_tte_minus_" + m] = values["mae_tte"] - values["mae_" + m]
    out = {}
    for key, mask in groups(panel).items():
        # Average over edits within each contributing parent before averaging parents.
        eligible = mask.any(-1)
        n = mask.sum(-1)
        weights = w[:, eligible]
        weights = ratio(weights, weights.sum(1, keepdims=True))
        stats = {a: {} for a in [*ALIASES, "macro"]}
        for metric, vals in values.items():
            parent = (vals * mask).sum(-1)[:, eligible] / n[eligible]
            draws = weights @ parent.T
            for j, a in enumerate(ALIASES):
                stats[a][metric] = interval(draws[:, j])
            stats["macro"][metric] = interval(draws.mean(1))
        out[key] = dict(parents=int(eligible.sum()), edits=int(mask.sum()), results=stats)
    return out


def report(panel):
    first = panel.trials("table").mean(-1)
    y = panel.trials("retest").mean(-1)
    base = panel.trials("rebase").mean(-1)
    frozen = open_frozen(panel)
    out = dict(primary=PRIMARY, within=decomposition(first, y))
    for split in SPLITS:
        predictions = {
            m: np.stack([test_predictions(frozen[split], a, PRIMARY, m) for a in ALIASES])
            for m in PREDICTORS
        }
        out[split] = dict(
            control={m: control(p, y) for m, p in predictions.items()},
            groups=describe_groups(panel, base, y, predictions),
        )
    write(R / f"{panel.env}-effects.json", out)
    print(panel.env, "within", out["within"]["fraction"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    report(Panel.open(p.parse_args().env))
