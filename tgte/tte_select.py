"""Fit sources, adapt on nested calibration prefixes, and seal decisions before retesting."""

import argparse
from dataclasses import dataclass

import numpy as np

from tgte.core import N, digest, read, write
from tgte.tte_method import (
    Basis,
    Transfer,
    augment,
    evaluate_functions,
    fit_rasch,
    fit_sources,
    matrix,
    rasch_difficulty,
    rasch_predict,
    target_only,
)
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS, Panel, sources, ties
from tgte.tte_pool import SEED, R, save_gzip

# These controls buy test-time source measurements not required by the inductive methods.
EXTRA = ("direct", "source_mean", "delta_mean")
PROBES = ("probe_random", "probe_direct", "probe_mean", "probe_shared")
CALIBRATED = (
    "tte",
    "unshared",
    "absolute",
    "irt",
    "target",
    "target_delta",
    "structural",
    "structural_unshared",
)
STATIC = ("random", "parent", "single_fit", "mean_fit", "shared", "structural_shared", *EXTRA)
METHODS = (*CALIBRATED, *STATIC, *PROBES)


def allocate(units, n):
    """Give two probes to a parent before moving to the next one.

    With only one probe the empirical ranking cannot change a choice. All
    planned budgets are even. For an odd extra unit, give a third evaluation.
    """
    if 1 < units < 2 * n:
        counts = np.zeros(n, dtype=int)
        counts[: units // 2] = 2
        counts[0] += units % 2
        return counts
    return np.full(n, units // n, dtype=int) + (np.arange(n) < units % n)


def cost(method, k, nt, ncal, ntrain, width, nsrc):
    cal = min(k, ncal) + k
    uses_base = method not in (
        "random",
        "direct",
        "source_mean",
        "probe_random",
        "probe_direct",
        "probe_mean",
    )
    extra = {
        "direct": 1,
        "source_mean": nsrc,
        "delta_mean": nsrc,
        "probe_direct": 1,
        "probe_mean": nsrc,
    }.get(method, 0)
    train = 0 if method in ("random", "parent", "target", "target_delta", "probe_random") or extra else nsrc
    if method == "single_fit":
        train = 1
    units = dict(
        cal_base=min(k, ncal) if method in CALIBRATED else 0,
        cal_edit=k if method in CALIBRATED else 0,
        test_base=int(uses_base) * nt,
        candidates=cal + int(not uses_base) * nt if method in PROBES else 0,
    )
    return {
        name: v * N
        for name, v in dict(
            **units,
            target=sum(units.values()),
            evaluation=nt,
            source_train=ntrain * (width + 1) * train,
            source_test=nt * (width + int(method == "delta_mean")) * extra,
        ).items()
    }


def preference(prediction, order):
    values = np.take_along_axis(np.abs(prediction - 0.5), order, axis=1)
    return np.take_along_axis(order, np.argsort(values, kind="stable", axis=1), axis=1)


def probes(ranking, units, read_trial):
    """Only request the probes charged to this baseline. No held-out retests are available."""
    counts = allocate(units, len(ranking))
    choices = []
    for i, qty in enumerate(counts):
        if not qty:
            choices.append(ranking[i, 0])
            continue
        idx = ranking[i, :qty]
        assert len(idx) == qty
        scores = read_trial(i, idx)
        choices.append(idx[np.argmin(abs(scores - 0.5))])
    return np.array(choices)


@dataclass
class SourceFit:
    s: list
    delta: Basis
    absolute: Basis
    structural: Basis
    irt: tuple

    @classmethod
    def train(cls, s, models, x, b, y):
        # No model trained on the held-out agent or family is used, including for the rotation.
        ref = np.stack([augment(x, p).reshape(y.shape[1] * y.shape[2], -1) for p in b])
        bases = [Basis.learn([models[a][key] for a in s], ref) for key in ["delta", "absolute"]]
        bases.append(Basis.learn([models[a]["structural"] for a in s], ref[0, :, 1:]))
        return cls(s, *bases, fit_rasch(ref, y.reshape(len(s), -1)))

    def project(self, target_x):
        return {
            key: Transfer(
                *basis.design(target_x[..., 1:] if key == "structural" else target_x), key == "absolute"
            )
            for key, basis in [
                ("delta", self.delta),
                ("absolute", self.absolute),
                ("structural", self.structural),
            ]
        }


def adapt(transfer, item, tx, k, test, pairs, labels):
    """Labels here are the measured target edits of the chosen calibration prefix only."""
    which = tuple(pairs[:k].T)
    cal_x = tx[which]
    assert len(labels) == len(cal_x) == k
    delta = cal_x[:, 0] - labels
    parent = tx[test, 0, 0]
    scores, z = {}, {}
    for method in ("tte", "unshared", "absolute", "structural", "structural_unshared"):
        direct = method == "absolute"
        design = transfer[
            "structural" if method.startswith("structural") else "absolute" if direct else "delta"
        ]
        scores[method], coords = design.predict(
            which, labels if direct else delta, test, parent, shared=not method.endswith("unshared")
        )
        z[method] = coords.tolist()
    scores["irt"] = rasch_predict(item[which], labels, item[test])
    scores["target"] = target_only(cal_x, labels, tx[test])
    scores["target_delta"] = (
        np.clip(tx[test, :, 0] - target_only(cal_x, delta, tx[test]), 0, 1) if k else tx[test, :, 0]
    )
    return scores, z


def select_fold(
    panel,
    fold,
    target,
    fit,
    x,
    target_base,
    source_test_base,
    source_test_edit,
    cal_outcomes,
    read_trial,
    seed=SEED,
):
    train, cal, test = panel.partition(fold)
    pairs = panel.calibration(fold, seed)
    order = np.stack([ties(panel.env, panel.ids[i], panel.width) for i in test])
    # Mask all training parents and unqueried calibration rows in the target design.
    selected = np.unique(np.r_[test, pairs[:, 0]])
    assert not np.intersect1d(selected, train).size
    base = np.zeros(len(x))
    base[selected] = target_base
    tx = augment(x, base)
    transfer = fit.project(tx)
    item = rasch_difficulty(fit.irt, tx)
    absolute = evaluate_functions(fit.absolute.models, tx[test])
    static = {
        "random": np.full(order.shape, 0.5),
        "parent": tx[test, :, 0],
        "single_fit": absolute[..., 0],
        "mean_fit": absolute.mean(axis=-1),
        "shared": tx[test, :, 0] - transfer["delta"].g[test],
        "structural_shared": tx[test, :, 0] - transfer["structural"].g[test],
        "direct": source_test_edit[0],
        "source_mean": source_test_edit.mean(axis=0),
        "delta_mean": tx[test, :, 0] - (source_test_base[:, :, None] - source_test_edit).mean(axis=0),
    }
    static = {m: np.clip(v, 0, 1) for m, v in static.items()}
    ranked = {m: preference(v, order) for m, v in static.items()}
    budgets = {}
    for k in BUDGETS:
        dynamic, z = adapt(transfer, item, tx, k, test, pairs, cal_outcomes[:k])
        if k == 0:
            np.testing.assert_allclose(dynamic["tte"], static["shared"])
            np.testing.assert_allclose(dynamic["structural"], static["structural_shared"])
        chosen = {m: v[:, 0] for m, v in ranked.items()}
        chosen.update({m: preference(v, order)[:, 0] for m, v in dynamic.items()})
        costs = {m: cost(m, k, len(test), len(cal), len(train), panel.width, len(fit.s)) for m in METHODS}
        for name, rule in zip(PROBES, ["random", "direct", "source_mean", "shared"], strict=True):
            chosen[name] = probes(ranked[rule], costs[name]["candidates"] // N, read_trial)
        assert all(costs[m]["target"] <= costs["tte"]["target"] for m in METHODS)
        budgets[str(k)] = dict(
            coords=z,
            cost=costs,
            decisions={m: j.tolist() for m, j in chosen.items()},
            predicted={m: v.tolist() for m, v in dynamic.items()},
        )
    return dict(
        target=target,
        sources=fit.s,
        fold=fold,
        test=test.tolist(),
        calibration=pairs.tolist(),
        source_coordinates=dict(
            delta=fit.delta.z.tolist(),
            absolute=fit.absolute.z.tolist(),
            structural=fit.structural.z.tolist(),
        ),
        predicted={m: v.tolist() for m, v in static.items()},
        budgets=budgets,
    )


def fit_panel(panel, base, edited, seed=SEED):
    x = matrix(panel)
    result = {split: {alias: [] for alias in ALIASES} for split in SPLITS}
    for fold in range(5):
        train, _, test = panel.partition(fold)
        models = fit_sources(x[train], base[:, train], edited[:, train])
        fits = {}
        pairs = panel.calibration(fold, seed)
        selected = np.unique(np.r_[test, pairs[:, 0]])
        for split in SPLITS:
            for a, target in enumerate(ALIASES):
                s = sources(target, split)
                idx = [ALIASES.index(i) for i in s]
                if tuple(s) not in fits:
                    fits[tuple(s)] = SourceFit.train(
                        s, models, x[train], base[idx][:, train], edited[idx][:, train]
                    )
                fit = fits[tuple(s)]
                out = select_fold(
                    panel,
                    fold,
                    target,
                    fit,
                    x,
                    base[a, selected],
                    base[idx][:, test],
                    edited[idx][:, test],
                    edited[a, pairs[:, 0], pairs[:, 1]],
                    lambda row, j: edited[a, test[row], j],
                    seed,
                )
                result[split][target].append(out)
        print(panel.env, seed, "fold", fold, flush=True)
    return result


def seal(panel):
    base = panel.trials("base").mean(axis=-1)[..., 0]
    table = panel.trials("table").mean(axis=-1)
    result = fit_panel(panel, base, table)
    env = panel.env
    checksum = digest(result)
    path = R / f"{env}-predictions.json.gz"
    lock = R / f"{env}-lock.json"
    frozen = dict(
        predictions=checksum,
        menus=digest(panel.menus),
        split=digest(read(R / f"{env}-split.json")),
        base=digest(base.tolist()),
        table=digest(table.tolist()),
        budgets=list(BUDGETS),
        methods=list(METHODS),
        seed=SEED,
    )
    if lock.exists():
        assert read(lock) == frozen
    save_gzip(path, result)
    write(lock, frozen)
    print(checksum, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    seal(Panel.open(p.parse_args().env))
