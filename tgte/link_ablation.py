"""Generate paired counterfactuals without using the held-out models' outcomes."""

import argparse
import itertools
import math
import random
from collections import Counter
from fractions import Fraction

import numpy as np

from tgte.browser import Browser
from tgte.core import N, digest, load_spec, read, write
from tgte.link_build import SEED, compute, save, variants, verify
from tgte.link_build import freeze as freeze_lengths
from tgte.link_pool import RESULT, RUN, originals, select
from tgte.link_report import LABELS, POLICIES, contrast, pct
from tgte.link_stats import audit, collect
from tgte.study import interval

LEVELS = {
    "relaxed": Fraction(1, 8),
    "half": Fraction(1, 2),
    "tight": Fraction(3, 4),
    "catalog": Fraction(1, 4),
}


def relative(group):
    left, right = group
    typical = [t["typical"] for t in group]
    n = math.prod(map(len, typical))
    failed = sum(y >= x for x, y in itertools.product(*typical))
    possible = sum(y < x for x, y in itertools.product(left["choices"].values(), right["choices"].values()))
    if failed * 2 < n or possible < 2:
        return None
    return dict(feasible=possible, over=failed, combinations=n)


def conditions(group):
    for arm, level in LEVELS.items():
        info = compute(group, level, catalog=arm == "catalog")
        if not info:
            continue
        spec = next(variants(group, info, ["link"]))
        spec["arm"] = arm
        yield spec, info
    info = relative(group)
    if info:
        spec = next(variants(group, info, ["join"]))
        spec.update(arm="cheaper", cheaper=True)
        yield spec, info


def freeze():
    baseline = load_spec(RESULT / "main/frozen.json")
    eligible = {t["task"]["id"]: t for t in read(RUN / "eligible.json")}
    frozen = dict(name="budget", seed=SEED, base_sha256=digest(baseline), groups=[], variants=[])
    with Browser("linktask") as browser:
        for record in baseline["groups"]:
            group = [eligible[k] for k in record["group"].split("+")]
            assert record["total"] == compute(group, Fraction(1, 4))["total"]
            checks = {}
            for spec, info in conditions(group):
                info["witnesses"] = verify(browser, group, spec)
                checks[spec["arm"]] = info
                frozen["variants"].append(spec)
            frozen["groups"].append(dict(group=record["group"], checks=checks))
    print(Counter(v["arm"] for v in frozen["variants"]))
    save(frozen)


def extend_groups(baseline, originals, additions):
    """Keep the original two purchases fixed, append one fresh item per group per pass."""
    groups = [[originals[k] for k in g["group"].split("+")] for g in baseline["groups"]]
    taken = {t["task"]["id"] for g in groups for t in g}
    if taken.intersection(t["task"]["id"] for t in additions):
        raise ValueError("An extension reuses a main task")
    extra = list(additions)
    random.Random(SEED).shuffle(extra)
    for k in (3, 4):
        for group in groups:
            for t in reversed(extra):
                if compute(group + [t], Fraction(1, 4)):
                    group.append(t)
                    extra.remove(t)
                    break
            if len(group) != k:
                raise ValueError(f"Insufficient eligible tasks for k={k}")
        yield k, [g.copy() for g in groups]


def lengths():
    baseline = load_spec(RESULT / "main/frozen.json")
    eligible = {t["task"]["id"]: t for t in read(RUN / "eligible.json")}
    path = RUN / "extension.json"
    tasks, rows, cost = originals(RUN / "extension-screen", path, "probe")
    with Browser() as browser:
        additions = [select(browser, t, rows[t["id"]]) for t in tasks]
    accepted = [t for t in additions if "choices" in t]
    write(RUN / "extension-selection.json", additions)
    write(RESULT / "extension-screen.json", dict(candidates=len(tasks), eligible=len(accepted), cost=cost))
    for k, groups in extend_groups(baseline, eligible, accepted):
        freeze_lengths(groups, f"k{k}", ("loose", "link"), Fraction(1, 4))


def analyze(name, workers):
    pool = load_spec(RESULT / name / "frozen.json")
    baseline = load_spec(RESULT / "main/frozen.json")
    if name == "budget":
        assert pool["base_sha256"] == digest(baseline)
    costs = {}
    scores = {}
    for policy in POLICIES:
        trials, costs[policy], model = collect(pool, policy)
        primary, _, previous = collect(baseline, policy)
        assert previous == model
        scores[policy] = {}
        for v in pool["variants"]:
            key = tuple(v["group"].split("+")[:2])
            arm = v["arm"]
            counts = trials[v["group"], arm]
            dest = scores[policy].setdefault("+".join(key), {})
            if name == "budget":
                dest[arm] = counts["success"] / N
            else:
                dest[f"{arm}_{name}"] = counts["success"] / N
            for control in ("loose", "link", "join"):
                dest[control] = primary["+".join(key), control]["success"] / N
    estimates = {}
    if name == "k4" and (RESULT / "k3/summary.json").exists():
        prev = read(RESULT / "k3/summary.json")["by_group"]
        for m in POLICIES:
            for g, d in scores[m].items():
                for a in ("loose_k3", "link_k3"):
                    d[a] = prev[m][g][a]
    if name == "budget":
        comparisons = [("link", x) for x in (*LEVELS, "cheaper")] + [("join", "cheaper")]
    else:
        comparisons = [
            ("link", "link_" + name),
            ("loose", "loose_" + name),
            ("loose_" + name, "link_" + name),
        ]
    if name == "k4" and "link_k3" in next(iter(scores[POLICIES[0]].values())):
        comparisons += [("link_k3", "link_k4"), ("loose_k3", "loose_k4")]
    for left, right in comparisons:
        paired_ids = [k for k, v in scores[POLICIES[0]].items() if right in v]

        def rates(arm):
            return np.array([[scores[m][g][arm] for g in paired_ids] for m in POLICIES])

        x, y = rates(left), rates(right)
        estimates[left + "-" + right] = dict(
            groups=len(paired_ids),
            left=float(x.mean()),
            right=float(y.mean()),
            delta=interval((x - y).mean(axis=0)),
            by_model={m: interval(a - b) for m, a, b in zip(POLICIES, x, y, strict=True)},
        )
    write(RESULT / name / "summary.json", dict(costs=costs, estimates=estimates, by_group=scores))
    if workers:
        audit(name, POLICIES, workers)
    tables(name, estimates, costs, workers)


def tables(name, estimates, costs, verified):
    title = {"budget": "预算和相对价格", "k3": "三件商品", "k4": "四件商品"}[name]
    labels = {
        "link": "Link 2 件 λ=0.25",
        "join": "Join 2 件",
        "loose": "Loose 2 件",
        "cheaper": "第二件更便宜",
        "catalog": "目录中位数",
        "relaxed": "λ=0.125",
        "half": "λ=0.5",
        "tight": "λ=0.75",
        "link_k3": "Link 3 件",
        "link_k4": "Link 4 件",
        "loose_k3": "Loose 3 件",
        "loose_k4": "Loose 4 件",
    }
    lines = [
        f"# WebShop 消融 · {title}",
        "",
        "[题面与验证路径](frozen.json) · [逐组统计](summary.json) · [实验方法](../protocol.md)",
        "",
        "每项比较限定在两种条件均有记录的组。按组配对，差值为左列成功率减右列成功率，以百分点表示。方括号为按组重采样 10,000 次的 95% 区间。跨模型均值先在同组内计算。",
        "",
        "| 左侧条件 | 右侧条件 | 组数 | 左侧 | 右侧 | 差值 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, v in estimates.items():
        a, b = key.split("-")
        lines.append(
            f"| {labels[a]} | {labels[b]} | {v['groups']} | {pct(v['left'])} | {pct(v['right'])} | {contrast(v['delta'])} |"
        )
    lines += [
        "",
        "## 分模型配对差",
        "",
        "| 比较 | " + " | ".join(LABELS[m] for m in POLICIES) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, v in estimates.items():
        a, b = key.split("-")
        lines.append(
            f"| {labels[a]} − {labels[b]} | "
            + " | ".join(contrast(v["by_model"][m]) for m in POLICIES)
            + " |"
        )
    cost = sum((Counter(c) for c in costs.values()), Counter())
    lines += ["", f"新增 {cost['episodes']:,} 次作答，推理批次共 {cost['seconds'] / 3600:.3f} 单卡小时。"]
    if verified:
        stats = read(RESULT / name / "replay.json")["replayed"]
        assert stats["episodes"] == cost["episodes"] and stats["steps"] == cost["steps"]
        lines += ["", f"[逐步回放](replay.json)核验了全部 {stats['steps']:,} 个动作。"]
    (RESULT / name / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["budget", "lengths", "report"])
    p.add_argument("--experiment", choices=["budget", "k3", "k4"], default="budget")
    p.add_argument("--audit", type=int, default=0)
    args = p.parse_args()
    if args.step == "budget":
        freeze()
    elif args.step == "lengths":
        lengths()
    else:
        analyze(args.experiment, args.audit)
