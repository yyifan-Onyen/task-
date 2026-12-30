"""Recompute the selection, prediction, cost and uncertainty tables from the sealed public panel."""

import argparse
import csv
from collections import Counter

import numpy as np

from tgte.core import N, digest, read, write
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS, Panel, sources, ties
from tgte.tte_pool import R, load_gzip
from tgte.tte_select import METHODS, PROBES, cost, preference, probes
from tgte.tte_stats import average, bootstrap, interval

PRIMARY = 32
LEVELS = (0.40, 0.35, 0.30, 0.25)
CRITERIA = ("deviation", "moderate", "success", "zero", "prediction_mae", "prediction_mse")


def outcomes(y):
    return {
        "deviation": abs(y - 0.5),
        "moderate": ((y >= 0.25) & (y <= 0.75)).astype(float),
        "success": y,
        "zero": (y == 0).astype(float),
    }


def test_predictions(records, alias, k, method):
    return np.concatenate(
        [
            np.asarray(
                f["predicted"][method]
                if method in f["predicted"]
                else f["budgets"][str(k)]["predicted"][method]
            )
            for f in records[alias]
        ]
    )


def choices(records, k, method):
    return np.array(
        [sum([f["budgets"][str(k)]["decisions"][method] for f in records[a]], []) for a in ALIASES],
        dtype=int,
    )


def chosen_scores(response, selected):
    return np.take_along_axis(response, selected[..., None], axis=-1)[..., 0]


def validate_selection(panel, frozen, table):
    """Check all choices including the exact number and identity of purchased trial attempts."""
    for split in SPLITS:
        for ai, alias in enumerate(ALIASES):
            records = frozen[split][alias]
            assert len(records) == 5
            for fold, record in enumerate(records):
                train, cal, test = panel.partition(fold)
                expected = sources(alias, split)
                assert (
                    record["sources"] == expected and record["target"] == alias and record["fold"] == fold
                )
                assert record["test"] == test.tolist()
                assert record["calibration"] == panel.calibration(fold).tolist()
                for z in record["source_coordinates"].values():
                    np.testing.assert_allclose(np.mean(z, axis=0), 0, atol=1e-10)
                order = np.stack([ties(panel.env, panel.ids[i], panel.width) for i in test])
                src = table[[ALIASES.index(s) for s in expected]][:, test]
                np.testing.assert_allclose(record["predicted"]["direct"], src[0])
                np.testing.assert_allclose(record["predicted"]["source_mean"], src.mean(0))
                for k in BUDGETS:
                    setting = record["budgets"][str(k)]
                    predictions = {**record["predicted"], **setting["predicted"]}
                    assert set(predictions) == set(METHODS) - set(PROBES)
                    ranks = {}
                    for m, pred in predictions.items():
                        scores = np.asarray(pred)
                        assert scores.shape == order.shape and scores.min() >= 0 and scores.max() <= 1
                        ranks[m] = preference(scores, order)
                        assert setting["decisions"][m] == ranks[m][:, 0].tolist()
                    for method in METHODS:
                        claim = cost(method, k, len(test), len(cal), len(train), panel.width, len(expected))
                        assert setting["cost"][method] == claim
                        if method in PROBES:
                            rule = dict(
                                zip(PROBES, ["random", "direct", "source_mean", "shared"], strict=True)
                            )[method]
                            checked = probes(
                                ranks[rule], claim["candidates"] // N, lambda i, j: table[ai, test[i], j]
                            )
                            assert checked.tolist() == setting["decisions"][method]


def open_frozen(panel):
    env = panel.env
    lock = read(R / f"{env}-lock.json")
    records = load_gzip(R / f"{env}-predictions.json.gz")
    assert digest(records) == lock["predictions"]
    assert lock["menus"] == digest(panel.menus)
    assert lock["split"] == digest(read(R / f"{env}-split.json"))
    table = panel.trials("table").mean(-1)
    assert lock["base"] == digest(panel.trials("base").mean(-1)[..., 0].tolist())
    assert lock["table"] == digest(table.tolist())
    validate_selection(panel, records, table)
    return records


def metrics(records, k, y):
    result = {}
    for method in METHODS:
        selected = choices(records, k, method)
        values = outcomes(chosen_scores(y, selected))
        if method not in PROBES:
            p = np.stack([test_predictions(records, alias, k, method) for alias in ALIASES])
            values["prediction_mae"] = np.abs(p - y).mean(-1)
            values["prediction_mse"] = np.square(p - y).mean(-1)
        result[method] = values
    return result


def summarize(records, k, y):
    values = metrics(records, k, y)
    w = bootstrap(y.shape[1])
    summary = {}
    for i, alias in enumerate([*ALIASES, "macro"]):

        def reduce_models(a):
            return a.mean(0) if alias == "macro" else a[i]

        rows = {}
        ref = records[alias if alias != "macro" else ALIASES[0]]
        for method in METHODS:
            c = ref[0]["budgets"][str(k)]["cost"][method]
            assert all(f["budgets"][str(k)]["cost"][method] == c for f in ref)
            rows[method] = dict(cost_per_fold=c, tte_minus={}, structural_minus={})
        for metric in CRITERIA:
            methods = [m for m in METHODS if metric in values[m]]
            v = np.stack([reduce_models(values[m][metric]) for m in methods], axis=1)
            stats = w @ v
            tte = stats[:, methods.index("tte")]
            structural = stats[:, methods.index("structural")]
            for j, m in enumerate(methods):
                rows[m][metric] = interval(stats[:, j])
                rows[m]["tte_minus"][metric] = interval(tte - stats[:, j])
                rows[m]["structural_minus"][metric] = interval(structural - stats[:, j])
        summary[alias] = rows
    return summary


def cost_frontier(by_budget):
    out = {}
    for alias in [*ALIASES, "macro"]:
        out[alias] = {}
        target = by_budget[str(PRIMARY)][alias]["tte"]["deviation"]["point"]
        for method in METHODS:
            grid = [
                (
                    by_budget[str(k)][alias][method]["deviation"]["point"],
                    by_budget[str(k)][alias][method]["cost_per_fold"]["target"],
                    k,
                )
                for k in BUDGETS
            ]
            thresholds = {f"{level:.2f}": level for level in LEVELS}
            thresholds.update(tte32=target)
            hit = {}
            for name, threshold in thresholds.items():
                valid = [(calls, k, y) for y, calls, k in grid if y <= threshold + 1e-12]
                if not valid:
                    hit[name] = None
                else:
                    calls, k, y = min(valid)
                    hit[name] = dict(target=calls, k=k, deviation=y)
            out[alias][method] = hit
    return out


def budget_comparisons(records, y):
    main = metrics(records, PRIMARY, y)["tte"]
    out = {}
    for k in BUDGETS:
        selected = choices(records, k, "tte")
        measured = outcomes(chosen_scores(y, selected))
        out[str(k)] = {}
        for j, a in enumerate([*ALIASES, "macro"]):
            sub = {}
            for metric in ("deviation", "moderate"):
                delta = measured[metric] - main[metric]
                sub[metric] = average(delta.mean(0) if a == "macro" else delta[j])
            changed = (selected != choices(records, PRIMARY, "tte")).astype(float)
            sub["changed"] = average(changed.mean(0) if a == "macro" else changed[j])
            out[str(k)][a] = sub
    return out


def export_rows(panel, records, y):
    with (R / f"{panel.env}-choices.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "holdout",
                "model",
                "fold",
                "k",
                "method",
                "parent",
                "j",
                "retest_wins",
                "deviation",
                "moderate",
            ]
        )
        for split in SPLITS:
            for k in BUDGETS:
                for m in METHODS:
                    chosen = choices(records[split], k, m)
                    scores = chosen_scores(y, chosen)
                    for a, alias in enumerate(ALIASES):
                        for i, idx in enumerate(panel.ids):
                            wins = int(scores[a, i] * 8)
                            writer.writerow(
                                [
                                    split,
                                    alias,
                                    i // len(panel.groups[0]),
                                    k,
                                    m,
                                    idx,
                                    chosen[a, i],
                                    wins,
                                    abs(scores[a, i] - 0.5),
                                    int(2 <= wins <= 6),
                                ]
                            )


def physical(panel):
    stages, devices = {}, Counter()
    for stage in ("base", "table", "retest", "rebase"):
        doc = read(R / f"{panel.env}-{stage}.json")
        pieces = Counter()
        for data in doc["policies"].values():
            pieces.update(data["cost"])
            devices.update(data["devices"])
        stages[stage] = dict(pieces)
    totals = Counter()
    for entry in stages.values():
        totals.update(entry)
    assert totals["episodes"] == 2 * len(ALIASES) * len(panel.ids) * (panel.width + 1) * N
    return dict(stages=stages, devices=dict(devices), total=dict(totals))


def report(panel):
    records = open_frozen(panel)
    y = panel.trials("retest").mean(-1)
    export_rows(panel, records, y)
    out = dict(physical=physical(panel), primary=PRIMARY)
    first = panel.trials("table").mean(-1)
    for split in SPLITS:
        results = {str(k): summarize(records[split], k, y) for k in BUDGETS}
        out[split] = dict(
            budgets=results, frontier=cost_frontier(results), vs32=budget_comparisons(records[split], y)
        )
        # First-pass prediction errors are reported only for methods that did not see target test edits.
        controls = summarize(records[split], PRIMARY, first)
        out[split]["prediction_check"] = {
            a: {
                m: {name: values[name] for name in ("prediction_mae", "prediction_mse")}
                for m, values in rows.items()
                if m not in PROBES
            }
            for a, rows in controls.items()
        }
        for name, val in results[str(PRIMARY)]["macro"].items():
            print(panel.env, split, name, round(val["deviation"]["point"], 5), flush=True)
    file = R / f"{panel.env}-results.json"
    write(file, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    report(Panel.open(p.parse_args().env))
