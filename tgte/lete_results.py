"""Recompute paired results, evaluation costs and action changes from sealed measurements."""

import argparse
from collections import Counter

import numpy as np

from tgte.core import digest, instruction, read, write
from tgte.lete_editor import data
from tgte.lete_eval import history, last, root
from tgte.lete_grpo import paths, runs
from tgte.lete_pool import SEED, SIZES, R


def estimate(x):
    """Average over seeds first. A bootstrap draw resamples complete original tasks."""
    a = np.asarray(x, float)
    if a.ndim == 1:
        a = a[None, :]
    parents = a.mean(0)
    seeds = a.mean(1)
    idx = np.random.default_rng(SEED).integers(len(parents), size=(10000, len(parents)))
    return dict(
        mean=float(parents.mean()),
        ci95=np.quantile(parents[idx].mean(1), [0.025, 0.975]).tolist(),
        seeds=seeds.tolist(),
        sd=float(seeds.std(ddof=1)) if len(seeds) > 1 else None,
    )


def metrics(y, tau=0.5):
    return dict(
        target=tau,
        success=y / 8,
        error=abs(y / 8 - tau),
        moderate=(y >= 2) & (y <= 6),
        zero=y == 0,
        partial=(y >= 1) & (y <= 7),
        perfect=y == 8,
    )


def groups(env, results, ids):
    n = 3 if env == "web" else 1
    arms = {k: [k] for k in results}
    for prefix in ["lete", "blind", "cross-lete"]:
        arms[prefix] = [prefix + str(k) for k in range(n)]
    return {k: np.array([[results[a][i] for i in ids] for a in v]) for k, v in arms.items()}


def summaries(env, s):
    ids = data(env)[1]["test"]
    final = read(root(env, s) / "results.json")
    ys = groups(env, final, ids)
    raw = {}
    for a, y in ys.items():
        assert y.min() >= 0 and y.max() <= 8
        raw[a] = metrics(y, {"tau25": 0.25, "tau75": 0.75}.get(a, 0.5))
    result = {}
    for a, x in raw.items():
        result[a] = {k: estimate(y) for k, y in x.items() if k != "target"}
        result[a]["tau"] = x["target"]
        result[a]["hist"] = np.bincount(ys[a].flatten(), minlength=9).tolist()
    contrasts = {}
    pairs = [("lete", b) for b in ("prompt", "blind", "random", "rule", "original", "cross-lete")]
    if env == "web":
        pairs += [(a, "lete0") for a in ("once", "three", "n25", "n50", "tau25", "tau75", "rule")]
        pairs.append(("tau75", "tau25"))
    for a, b in pairs:
        comparisons = (
            ["moderate", "success"]
            if raw[a]["target"] != raw[b]["target"]
            else ["error", "moderate", "success"]
        )
        contrasts[a + "-" + b] = {k: estimate(raw[a][k].astype(float) - raw[b][k]) for k in comparisons}
    return dict(parents=len(ids), methods=result, contrasts=contrasts)


def changed(m, a, b):
    ca, cb = [m["choices"][j] for j in (a, b)]
    x, y = [set(c["ids"]) for c in (ca, cb)]

    def kinds(c):
        return sorted(e["field"] if isinstance(e, dict) else e for e in c["edit"])

    def cap(c):
        return next(
            (e["value"] for e in c["edit"] if isinstance(e, dict) and e["field"] == "max_cents"), None
        )

    u, v = cap(ca), cap(cb)
    return dict(
        add=x < y,
        remove=y < x,
        replace=bool(x - y and y - x),
        fewer=len(y) < len(x),
        more=len(y) > len(x),
        shared=bool(x & y),
        change_fields=kinds(ca) != kinds(cb),
        relax_price=u is not None and v is not None and v > u,
        drop_price=u is not None and v is None,
        tighten_price=u is not None and v is not None and v < u,
    )


def behavior(env, s):
    menus, split = data(env)
    hist = history(env, s, last(env))
    chosen = read(R / "evaluation" / env / "locked.json")[s]
    out = {}
    for prefix in ("lete", "blind", "prompt", "rule", "random"):
        counts = {k: Counter() for k in ("all", "zero", "perfect", "partial")}
        fields = {k: Counter() for k in ("first", "second", "selected")}
        for a in hist:
            if not a.startswith(prefix):
                continue
            for i in split["test"]:
                (j, y), (k, z) = hist[a][i]
                event = changed(menus[i], j, k)
                event.update(n=1, keep_second=chosen[a][i] == k, improved=abs(z - 4) < abs(y - 4))
                for bucket in ["all", {0: "zero", 8: "perfect"}.get(y, "partial")]:
                    counts[bucket].update(event)
                for t, q in zip(fields, (j, k, chosen[a][i]), strict=True):
                    edits = menus[i]["choices"][q]["edit"]
                    fields[t][
                        "+".join(sorted(e["field"] if isinstance(e, dict) else e for e in edits))
                    ] += 1
        out[prefix] = dict(counts=counts, fields=fields)
    return out


def cross(env):
    menus, split = data(env)
    locked = read(R / "evaluation" / env / "locked.json")
    ys = {s: read(root(env, s) / "results.json") for s in SIZES}
    outcomes = {}
    transfer = {}
    for s, other in (SIZES, SIZES[::-1]):
        orig = []
        foreign = []
        for a in sorted(k for k in locked[s] if k.startswith("lete")):
            orig.append([ys[s][a][i] for i in split["test"]])
            foreign.append([ys[other]["cross-" + a][i] for i in split["test"]])
            for i, j in locked[s][a].items():
                assert locked[other]["cross-" + a][i] == j
                counts = {s: ys[s][a][i], other: ys[other]["cross-" + a][i]}
                item = outcomes.setdefault((i, j), dict(i=i, j=j, scores=counts, sources=[]))
                assert item["scores"] == counts
                item["sources"].append(s + "-" + a)
        x, y = np.array(orig), np.array(foreign)
        transfer[s] = dict(
            source=estimate(abs(x / 8 - 0.5)),
            foreign=estimate(abs(y / 8 - 0.5)),
            difference=estimate(abs(y / 8 - 0.5) - abs(x / 8 - 0.5)),
            foreign_moderate=estimate((2 <= y) & (y <= 6)),
            paired_zero=estimate((x == 0) & (y == 0)),
        )
    # Include every identically worded final task seen by both solvers, regardless of proposer.
    measured = [
        {
            (q["i"], q["j"]): q["w"]
            for q in read(root(env, s) / "scores-0.json")["scores"]
            if q["j"] is not None
        }
        for s in SIZES
    ]
    common = set(measured[0]) & set(measured[1])
    zeros = []
    for i, j in sorted(common):
        if any(m[i, j] for m in measured):
            continue
        choice = menus[i]["choices"][j]
        text = instruction(menus[i]["task"], choice["edit"]) if env == "web" else choice["instruction"]
        zeros.append(
            dict(
                i=i,
                j=j,
                instruction=text,
                lete=outcomes.get((i, j), {}).get("sources", []),
                runs={s: [a for a, by_i in locked[s].items() if by_i[i] == j] for s in SIZES},
            )
        )
    write(R / (env + "-double-zero.json"), zeros)
    return dict(
        transfer=transfer,
        unique_lete=len(outcomes),
        zero_lete=sum(bool(q["lete"]) for q in zeros),
        unique_common=len(common),
        zero_common=len(zeros),
    )


def training_cost(run):
    meta = read(paths(run)[1])
    assert meta["curve_sha256"] == digest(meta["curve"]) and meta["config"] == run
    curve = meta["curve"]
    assert len(curve) == (52 if run["env"] == "solver" else 64)
    assert sum(r["informative"] for r in curve) > 0
    return Counter(
        episodes=len(curve) * 16 if run["env"] == "solver" else 0,
        updates=len(curve),
        seconds=meta["seconds"],
        input_tokens=sum(r["input_tokens"] for r in curve),
        output_tokens=sum(r["output_tokens"] for r in curve),
    )


def divide(cost, count):
    return {k: v / count for k, v in cost.items()} if count else None


def expense(env, s):
    table = Counter(read(R / (env + "-table.json"))[s]["cost"])
    actual = Counter()
    trial, final = {}, {}
    for t in range(last(env) + 1):
        block = read(root(env, s) / f"scores-{t}.json")
        actual.update(block["cost"])
        for q in block["scores"]:
            key = (q["i"], q["j"])
            target = trial if t else final
            assert key not in target
            target[key] = Counter(
                {k: q[k] for k in ("input_tokens", "output_tokens", "seconds")}, episodes=8
            )
    hist = history(env, s, last(env))
    choices = read(R / "evaluation" / env / "locked.json")[s]
    outcomes = read(root(env, s) / "results.json")
    training = {c["run"]: training_cost(c) for c in runs() if c["size"] == s and c["env"] == env}
    total_editor = Counter()
    by_arm = {}
    for a in choices:
        if a.startswith("cross"):
            continue
        base = "lete0" if a == "once" else a
        effort = Counter()
        for i, j in choices[a].items():
            effort.update(final[i, j])
            if a != "original":
                for k, y in hist[base][i][: (1 if a == "once" else 3)]:
                    effort.update(trial[i, k])
        if a not in ("original", "random"):
            rounds = 1 if a in ("once", "rule") else (3 if a == "three" else 2)
            for t in range(1, rounds + 1):
                cost = read(
                    root(env, s) / f"proposals-{t}" / (("prompt" if a == "rule" else base) + ".json")
                )["cost"]
                effort.update(cost)
                if a not in ("once", "rule"):
                    total_editor.update(cost)
        count = sum(2 <= n <= 6 for n in outcomes[a].values())
        by_arm[a] = dict(qualified=count, online=effort, per_qualified=divide(effort, count))
        if a in training:
            by_arm[a]["with_training_and_table"] = divide(effort + training[a] + table, count)
    aggregate = Counter()
    for c in training.values():
        aggregate.update(c)
    return dict(
        table=table,
        editor_training=aggregate,
        editor_inference=total_editor,
        solver_eval=actual,
        logical=by_arm,
    )


def value(s):
    ids = data("web")[1]["test"]
    scores = {}
    train_cost, eval_cost = Counter(), Counter()
    for c in runs():
        if c["env"] != "solver" or c["size"] != s:
            continue
        path = R / "value" / s / (c["run"] + ".json")
        row = read(path)
        assert row["config"] == c and row["adapter_sha256"] == read(paths(c)[1])["adapter_sha256"]
        scores[c["run"]] = row["scores"]
        train_cost.update(training_cost(c))
        eval_cost.update(row["cost"])
    result = {}
    for part in ("original", "edited"):
        a, b = [
            np.array([[scores[arm + str(k)][part][i] / 8 for i in ids] for k in range(3)])
            for arm in ("original", "mix")
        ]
        result[part] = dict(original=estimate(a), mix=estimate(b), delta=estimate(b - a))
    return dict(results=result, train_cost=train_cost, eval_cost=eval_cost)


def analyze(env):
    if env == "value":
        write(R / "value-results.json", {s: value(s) for s in SIZES})
        return
    results = {s: dict(**summaries(env, s), behavior=behavior(env, s), cost=expense(env, s)) for s in SIZES}
    results["cross"] = cross(env)
    write(R / (env + "-results.json"), results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=("web", "alf", "value", "all"), default="all", nargs="?")
    a = p.parse_args()
    for env in ["web", "alf", "value"] if a.env == "all" else [a.env]:
        analyze(env)
