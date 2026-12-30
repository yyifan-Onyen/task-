"""Prespecified supplementary selections, sensitivity checks and task exports."""

import argparse
import gzip
import json

import numpy as np

from tgte.core import N, digest, instruction, read, write
from tgte.tte_inventory import web_subsets
from tgte.tte_method import augment, fit_sources, matrix, rasch_difficulty
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS, Panel, floor, sources, ties
from tgte.tte_pool import R, load_gzip, save_gzip
from tgte.tte_results import PRIMARY, choices, chosen_scores, open_frozen, outcomes, test_predictions
from tgte.tte_select import PROBES, SourceFit, adapt, preference
from tgte.tte_stats import bootstrap, interval

REPEATS = 20
REPEATED = ("tte", "absolute", "target", "irt")
BASELINES = (
    "random",
    "direct",
    "source_mean",
    "irt",
    "target",
    "shared",
    "absolute",
    "structural",
    "probe_random",
    "probe_shared",
    "probe_mean",
)


def stress_choices(panel, base, table, decisions):
    """Reuse the fixed source fit for alternative calibration samples. Never consult a retest."""
    x = matrix(panel)
    width = panel.width
    size = len(panel.ids)
    arr = {
        s: {m: np.empty((len(BUDGETS), REPEATS, len(ALIASES), size), int) for m in REPEATED} for s in SPLITS
    }
    full = np.empty((len(ALIASES), size), int)
    for f in range(5):
        train, cal, test = panel.partition(f)
        order = np.stack([ties(panel.env, panel.ids[i], width) for i in test])
        models = fit_sources(x[train], base[:, train], table[:, train])
        samples = [panel.calibration(f, seed) for seed in range(REPEATS)] + [panel.calibration(f)]
        fits = {}
        for a, target in enumerate(ALIASES):
            full[a, test] = preference(table[a, test], order)[:, 0]
            masked = np.zeros(size)
            idx = np.r_[cal, test]
            masked[idx] = base[a, idx]
            tx = augment(x, masked)
            for s in SPLITS:
                src = sources(target, s)
                idx = [ALIASES.index(name) for name in src]
                if tuple(src) not in fits:
                    fits[tuple(src)] = SourceFit.train(
                        src, models, x[train], base[idx][:, train], table[idx][:, train]
                    )
                fit = fits[tuple(src)]
                transfer = fit.project(tx)
                item = rasch_difficulty(fit.irt, tx)
                for r, pairs in enumerate(samples):
                    for j, k in enumerate(BUDGETS):
                        labels = table[a, pairs[:k, 0], pairs[:k, 1]]
                        dynamic, _ = adapt(transfer, item, tx, k, test, pairs, labels)
                        for m in REPEATED:
                            picked = preference(dynamic[m], order)[:, 0]
                            if r == REPEATS:
                                assert (
                                    picked.tolist()
                                    == decisions[s][target][f]["budgets"][str(k)]["decisions"][m]
                                )
                            else:
                                arr[s][m][j, r, a, test] = picked
        print(panel.env, "sensitivity fold", f, flush=True)
    return dict(
        seed_count=REPEATS,
        full=full.tolist(),
        repeated={s: {m: a.tolist() for m, a in vals.items()} for s, vals in arr.items()},
    )


def seal(panel):
    env = panel.env
    frozen = open_frozen(panel)
    base = panel.trials("base").mean(-1)[..., 0]
    table = panel.trials("table").mean(-1)
    result = stress_choices(panel, base, table, frozen)
    result["main"] = digest(frozen)
    save_gzip(R / f"{env}-stress-lock.json.gz", result)


def sample_weights(panel, variant):
    if variant == "by_floor":
        rooms = [floor(i) for i in panel.ids]
        groups = sorted(set(rooms))
        # Sample floor plans with replacement, maintaining all original-level observations.
        columns = np.array([groups.index(room) for room in rooms])
        weights = bootstrap(len(groups))[:, columns]
        return weights / weights.sum(1, keepdims=True)
    if variant == "all":
        return bootstrap(len(panel.ids))
    if variant in ("no_conflicts", "no_flags"):
        drop = {"conflict"} if variant == "no_conflicts" else {"conflict", "unclear"}
        excluded = {r["parent"] for r in read(R / "web-review.json")["sample"] if r["rating"] in drop}
    else:
        excluded = set(panel.ids) - web_subsets(panel)[variant]
    ids = [idx for idx, i in enumerate(panel.ids) if i not in excluded]
    assert len(ids) == len(panel.ids) - len(excluded)
    raw = bootstrap(len(ids))
    weights = np.zeros((len(raw), len(panel.ids)))
    weights[:, ids] = raw
    return weights


def sensitivities(panel, records, y, stress, split):
    variants = ["all"] + (
        ["by_floor"] if panel.env == "alf" else ["no_conflicts", "no_flags", *web_subsets(panel)]
    )
    metrics = {m: outcomes(chosen_scores(y, choices(records, PRIMARY, m))) for m in ("tte", *BASELINES)}
    for m in metrics:
        if m not in PROBES:
            p = np.stack([test_predictions(records, a, PRIMARY, m) for a in ALIASES])
            metrics[m]["prediction_mae"] = abs(p - y).mean(-1)
    metrics["full_trial"] = outcomes(chosen_scores(y, np.array(stress["full"])))
    metrics["uniform_expected"] = {m: t.mean(-1) for m, t in outcomes(y).items()}
    report = {}
    for variant in variants:
        w = sample_weights(panel, variant)
        out = {}
        for label in ["deviation", "moderate", "prediction_mae"]:
            rows = {m: vals[label].mean(0) for m, vals in metrics.items() if label in vals}
            out[label] = {
                m: dict(score=interval(w @ v), tte_minus=interval(w @ (rows["tte"] - v)))
                for m, v in rows.items()
            }
        report[variant] = dict(parents=int((w[0] > 0).sum()), **out)
    seeds = {}
    for j, k in enumerate(BUDGETS):
        vals = {}
        for m in REPEATED:
            indices = np.array(stress["repeated"][split][m][j])
            scores = np.take_along_axis(y[None], indices[..., None], axis=-1)[..., 0]
            vals[m] = abs(scores - 0.5)
        cur = {}
        for m, v in vals.items():
            error = v.mean((1, 2))
            gap = vals["tte"] - v
            cur[m] = dict(
                deviation=interval(sample_weights(panel, "all") @ v.mean((0, 1))),
                range=[float(error.min()), float(error.max())],
                tte_minus=interval(sample_weights(panel, "all") @ gap.mean((0, 1))),
                lower_in=int((gap.mean((1, 2)) < 0).sum()),
                by_seed=error.tolist(),
            )
        seeds[str(k)] = cur
    report["calibration"] = seeds
    report["full_trial_target_per_fold"] = len(panel.groups[0]) * panel.width * N
    return report


def tasks(panel, result, y):
    """A portable list of generated tasks, including independent observed results."""
    path = R / f"{panel.env}-tasks.jsonl.gz"
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        for split in SPLITS:
            idx = choices(result[split], PRIMARY, "tte")
            for a, alias in enumerate(ALIASES):
                for i, item in enumerate(panel.ids):
                    j = int(idx[a, i])
                    m = panel.menus[item]
                    c = m["choices"][j]
                    prompt = instruction(m["task"], c["edit"]) if panel.env == "web" else c["instruction"]
                    row = dict(
                        holdout=split,
                        agent=alias,
                        parent=item,
                        j=j,
                        instruction=prompt,
                        edit=c["edit"],
                        predicted=result[split][alias][i // len(panel.groups[0])]["budgets"][str(PRIMARY)][
                            "predicted"
                        ]["tte"][i % len(panel.groups[0])][j],
                        wins=int(N * y[a, i, j]),
                        trials=N,
                    )
                    f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())


def report(panel):
    env = panel.env
    frozen = open_frozen(panel)
    stress = load_gzip(R / f"{env}-stress-lock.json.gz")
    assert stress["main"] == digest(frozen)
    y = panel.trials("retest").mean(-1)
    out = {s: sensitivities(panel, frozen[s], y, stress, s) for s in SPLITS}
    write(R / f"{env}-robust.json", out)
    tasks(panel, frozen, y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    p.add_argument("--seal", action="store_true")
    args = p.parse_args()
    (seal if args.seal else report)(Panel.open(args.env))
