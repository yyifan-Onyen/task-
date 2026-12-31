"""Rebuild the numeric bodies of the English tables using only the archived measurements."""

import argparse
import json
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "tte"
ENVS = ("web", "alf")
AGENTS = ("q4", "q8", "l3", "l8", "g4", "g12")
NAMES = ("Qwen3 4B", "Qwen3 8B", "Llama 3.2 3B", "Llama 3.1 8B", "Gemma 3 4B", "Gemma 3 12B")
METHODS = {
    "random": "Random choice",
    "parent": "Parent score",
    "single_fit": "Single fit",
    "mean_fit": "Mean fit",
    "direct": "Single measured",
    "source_mean": "Mean measured",
    "delta_mean": "Mean measured effect",
    "target": "Target ridge",
    "target_delta": "Target clipped effect",
    "irt": "Rasch",
    "absolute": "Direct success",
    "structural_unshared": "Structural, no mean",
    "structural_shared": "Structural, shared",
    "structural": "Structural",
    "unshared": "TTE, no mean",
    "shared": "Shared",
    "tte": "TTE",
    "probe_random": "Random trials",
    "probe_shared": "Shared + trials",
    "probe_direct": "Single measured + trials",
    "probe_mean": "Mean measured + trials",
}
BREAKS = ("single_fit", "direct", "target", "structural_unshared", "unshared", "probe_random")
K = (0, 8, 16, 32, 64)


def read(env, kind):
    return json.loads((RESULTS / f"{env}-{kind}.json").read_text())


def score(v, places=4):
    if v is None:
        return "---"
    value = f"{abs(v['point']):.{places}f}".replace("0.", ".", 1)
    return "$-" + value + "$" if v["point"] < 0 else value


def pct(v):
    return f"{v['point'] * 100:.2f}"


def bounds(v):
    lo, hi = v["ci95"]
    return f"$[{lo:.4f}, {hi:.4f}]$".replace("0.", ".")


def row(*cells):
    return " & ".join(map(str, cells)) + r"\\"


def paired_displays(data):
    for method, name in METHODS.items():
        if method in BREAKS:
            yield r"\midrule"
        counts, estimates = [], []
        for env in ENVS:
            z = data[env]
            f = z["family"]["budgets"]["32"]["macro"][method]
            a = z["agent"]["budgets"]["32"]["macro"][method]
            count = f["cost_per_fold"]
            counts.append([count[k] for k in ("target", "source_train", "source_test")])
            estimates.extend([score(a["deviation"]), score(f["deviation"]), pct(f["moderate"])])
        both = (f"{w}/{h}" for w, h in zip(*counts, strict=True))
        yield row(name, *both, *estimates)


def agents(data, transfer):
    for idx, env in enumerate(ENVS):
        if idx:
            yield r"\midrule"
        for a, name in zip(AGENTS, NAMES, strict=True):
            z = data[env]["family"]["budgets"]["32"][a]
            dev = z["tte"]["deviation"]
            yield row(
                f"{name} ({a})",
                f"{transfer[env]['models'][a]['base']['point'] * 100:.3f}",
                *(score(z[m]["prediction_mae"]) for m in ("target", "absolute", "tte")),
                *(score(z[m]["deviation"]) for m in ("target", "probe_shared")),
                score(dev),
                bounds(dev),
                pct(z["tte"]["moderate"]),
            )


def pair_table(transfer):
    for x, y in combinations(AGENTS, 2):
        pair = f"{x}-{y}"
        cells = []
        for env in ENVS:
            r = transfer[env]["second"]["pairs"][pair]
            cells.extend([score(r[k], 3) for k in ("base", "absolute", "delta", "rank")])
            cells.append(r["counts"]["variable"])
        yield row(pair, *cells)
    yield r"\midrule"
    for group, name in (("family", "Same family"), ("across", "Other family"), ("all", "All pairs")):
        cells = []
        for env in ENVS:
            r = transfer[env]["second"]["average"][group]
            cells.extend([score(r[k], 3) for k in ("base", "absolute", "delta", "rank")])
            counts = 0
            for key, v in transfer[env]["second"]["pairs"].items():
                a, b = key.split("-")
                if group == "all" or (a[0] == b[0]) == (group == "family"):
                    counts += v["counts"]["variable"]
            cells.append(counts)
        yield row(name, *cells)


def budgets(data):
    for idx, env in enumerate(ENVS):
        if idx:
            yield r"\midrule"
        for k in K:
            m = data[env]["family"]["budgets"][str(k)]["macro"]
            diff = m["probe_shared"]["tte_minus"]["deviation"]
            yield row(
                k,
                m["tte"]["cost_per_fold"]["target"],
                *(
                    score(m[a]["deviation"])
                    for a in (
                        "tte",
                        "structural",
                        "absolute",
                        "irt",
                        "target",
                        "probe_random",
                        "probe_shared",
                    )
                ),
                score(diff),
                bounds(diff),
            )


def primary(data, reference, main):
    if main:
        order = [
            "target",
            "target_delta",
            "irt",
            "absolute",
            "structural",
            "tte",
            "probe_random",
            "probe_shared",
        ]
    else:
        order = ["target", "target_delta", "irt", "absolute", "structural", "shared", "tte", "zero"]
    for method in order:
        if method in ("probe_random", "zero"):
            yield r"\midrule"
        cells = []
        for env in ENVS:
            m = data[env]["family"]["budgets"]["32"]["macro"]
            if main:
                this = m[method]
                assert this["cost_per_fold"]["target"] == m["tte"]["cost_per_fold"]["target"]
                assert this["cost_per_fold"]["source_test"] == 0
                for metric, func, compare in (("deviation", score, min), ("moderate", pct, max)):
                    best = compare(m[a][metric]["point"] for a in order)
                    v = func(this[metric])
                    cells.append(r"\textbf{" + v + "}" if this[metric]["point"] == best else v)
            else:
                r = reference[env]["family"]["macro"]["forecasts"][method]
                cells.extend([score(r[k]) for k in ("mae", "mse")])
        yield row(METHODS.get(method, "Constant zero"), *cells)


def tables():
    data = {e: read(e, "results") for e in ENVS}
    reference = {e: read(e, "reference") for e in ENVS}
    transfer = {e: read(e, "transfer") for e in ENVS}
    for env in ENVS:
        assert set(data[env]["family"]["budgets"]["32"]["macro"]) == set(METHODS)
        assert tuple(data[env]["family"]["budgets"]) == tuple(map(str, K))
    return {
        "selection": primary(data, reference, True),
        "prediction": primary(data, reference, False),
        "strategies": paired_displays(data),
        "agents": agents(data, transfer),
        "pairs": pair_table(transfer),
        "budgets": budgets(data),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    for_check = parser.parse_args().check
    for name, body in tables().items():
        path = HERE / "tte_acl" / ("rows-" + name + ".tex")
        text = "% Generated from results/tte by paper/tte_tables.py\n" + "\n".join(body) + "\n"
        if for_check:
            if text != path.read_text():
                raise SystemExit(f"Regenerate {path}")
        else:
            path.write_text(text)
        print(path.name, text.count(r"\\"), "rows")
