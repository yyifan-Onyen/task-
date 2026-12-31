"""Populate and cross-check Chinese paper tables from the same score panels as the English paper."""

import argparse
import re
from functools import lru_cache
from itertools import combinations
from pathlib import Path

if __package__:
    from .tte_tables import AGENTS, ENVS, METHODS, NAMES, K, read
else:
    from tte_tables import AGENTS, ENVS, METHODS, NAMES, K, read

ARTICLE = Path(__file__).with_name("tte.md")
LABELS = {
    "random": "随机选一项",
    "parent": "原题分数",
    "single_fit": "单源外推",
    "mean_fit": "多源外推平均",
    "direct": "单源实测迁移",
    "source_mean": "多源实测平均",
    "delta_mean": "实测平均增量",
    "target": "仅目标成功率",
    "target_delta": "仅目标非负增量",
    "irt": "解释性 IRT",
    "absolute": "直接预测成功率",
    "structural_unshared": "结构版去共享",
    "structural_shared": "结构版去个性化",
    "structural": "结构版",
    "unshared": "TTE 去共享",
    "shared": "TTE 去个性化",
    "tte": "TTE",
    "probe_random": "随机排序试做",
    "probe_shared": "共享排序试做",
    "probe_direct": "单源实测试做",
    "probe_mean": "多源实测试做",
}
ENV_NAMES = {"web": "购物", "alf": "家务"}
SOURCE = lru_cache(None)(read)
BODY = re.compile(r"<!-- data:([a-z_]+) -->.*?<!-- /data -->", re.S)


def result(e, key="macro", budget=32, split="family"):
    return SOURCE(e, "results")[split]["budgets"][str(budget)][key]


def value(x, digits=4):
    if x is None:
        return "—"
    if isinstance(x, dict):
        x = x["point"]
    return f"{x:.{digits}f}".replace("-", "−")


def interval(x):
    return f"{value(x)} [{value(x['ci95'][0])}, {value(x['ci95'][1])}]"


def percentage(x):
    return value(x["point"] * 100, 2) + "%"


def markdown_table(header, rows, left=1):
    def line(cells):
        if len(cells) != len(header):
            raise ValueError(cells)
        return "| " + " | ".join(map(str, cells)) + " |"

    align = ["---"] * left + ["---:"] * (len(header) - left)
    return "\n".join([line(header), line(align), *[line(data) for data in rows]])


def summary():
    rows = []
    for env in ENVS:
        m = result(env)
        trial = m["probe_shared"]
        rows.append(
            [
                ENV_NAMES[env],
                m["tte"]["cost_per_fold"]["target"],
                value(m["target"]["deviation"]),
                value(m["structural"]["deviation"]),
                value(m["tte"]["deviation"]),
                value(m["probe_random"]["deviation"]),
                value(trial["deviation"]),
                interval(trial["tte_minus"]["deviation"]),
            ]
        )
    return markdown_table(
        ["环境", "作答", "仅目标", "结构版", "TTE", "随机试做", "共享试做", "TTE 减共享试做（95% 区间）"],
        rows,
    )


def originals():
    rows = []
    for alias, name in zip(AGENTS, NAMES, strict=True):
        row = [f"{name}（{alias}）"]
        for env in ENVS:
            base = SOURCE(env, "base-results")[alias]
            p = SOURCE(env, "base")["policies"][alias]["cost"]
            row.extend(
                [
                    f"{p['wins']} / {p['episodes']}",
                    value(100 * base["success"]["point"], 3) + "%",
                    base["all_wrong"],
                ]
            )
        rows.append(row)
    return markdown_table(
        ["目标模型", "购物成功", "成功率", "全错题", "家务成功", "成功率", "全错题"], rows
    )


def correlations():
    rows = []
    for e in ENVS:
        for stage, name in (("first", "首轮"), ("second", "复测"), ("sixteen", "合并")):
            t = SOURCE(e, "transfer")[stage]
            m = t["average"]["all"]
            count = SOURCE(e, "coverage")["correlations"][stage]["all"]["defined"]["gap"]
            n = sum(q["counts"]["variable"] for q in t["pairs"].values())
            rows.append(
                [
                    ENV_NAMES[e] + name,
                    count,
                    value(m["absolute"]),
                    value(m["delta"]),
                    interval(m["gap"]),
                    value(m["rank"]),
                    str(n),
                ]
            )
    return markdown_table(
        ["样本", "模型对", "改后", "增量", "增量减改后（95% 区间）", "同题秩次", "可排序"], rows
    )


def prediction():
    rows = []
    for m in ("target", "target_delta", "irt", "structural", "shared", "tte", "absolute", "zero"):
        row = [LABELS.get(m, "恒报零分")]
        for e in ENVS:
            q = SOURCE(e, "reference")["family"]["macro"]["forecasts"][m]
            row.extend(value(q[k]) for k in ("mae", "mse", "mae_zero_part"))
        rows.append(row)
    return markdown_table(["预测器", "购物 MAE", "MSE", "零分贡献", "家务 MAE", "MSE", "零分贡献"], rows)


def mae_agents():
    rows = []
    for a, name in zip(AGENTS, NAMES, strict=True):
        row = [name]
        for e in ENVS:
            z = result(e, a)
            row.extend(value(z[m]["prediction_mae"]) for m in ("target", "absolute", "tte"))
        rows.append(row)
    return markdown_table(["目标模型", "购物仅目标", "直接", "TTE", "家务仅目标", "直接", "TTE"], rows)


def main_results():
    rows = []
    for m in (
        "random",
        "single_fit",
        "mean_fit",
        "direct",
        "source_mean",
        "target",
        "target_delta",
        "irt",
        "absolute",
        "structural",
        "tte",
        "probe_random",
        "probe_shared",
        "probe_mean",
    ):
        row = [LABELS[m]]
        for e in ENVS:
            z = result(e)[m]
            row.extend([value(z["deviation"]), percentage(z["moderate"])])
        rows.append(row)
    return markdown_table(["方法", "购物偏差", "购物适中", "家务偏差", "家务适中"], rows)


def selection_by_agent():
    rows = []
    for a, name in zip(AGENTS, NAMES, strict=True):
        row = [name]
        for e in ENVS:
            z = result(e, a)
            row.extend(
                [
                    value(z["tte"]["deviation"]),
                    percentage(z["tte"]["moderate"]),
                    value(z["probe_shared"]["deviation"]),
                ]
            )
        rows.append(row)
    return markdown_table(
        ["目标模型", "购物 TTE", "适中", "共享试做", "家务 TTE", "适中", "共享试做"], rows
    )


def budgets():
    rows = []
    for e in ENVS:
        for k in K:
            m = result(e, budget=k)
            gap = m["probe_shared"]["tte_minus"]["deviation"]
            rows.append(
                [
                    ENV_NAMES[e],
                    k,
                    m["tte"]["cost_per_fold"]["target"],
                    *(
                        value(m[a]["deviation"])
                        for a in ("tte", "absolute", "target", "probe_random", "probe_shared")
                    ),
                    interval(gap),
                ]
            )
    return markdown_table(
        ["环境", "题对", "作答", "TTE", "直接", "仅目标", "随机试做", "共享试做", "TTE 减共享试做"], rows
    )


def ablations():
    rows = []
    for e in ENVS:
        for m in (
            "tte",
            "shared",
            "unshared",
            "absolute",
            "structural",
            "structural_shared",
            "structural_unshared",
        ):
            z = result(e)[m]
            base = "structural_minus" if m.startswith("structural") else "tte_minus"
            gap = "—" if m in ("tte", "structural") else interval(z[base]["deviation"])
            rows.append(
                [
                    ENV_NAMES[e],
                    LABELS[m],
                    z["cost_per_fold"]["target"],
                    value(z["prediction_mae"]),
                    value(z["deviation"]),
                    gap,
                ]
            )
    return markdown_table(["环境", "版本", "目标作答", "MAE", "偏差", "完整版减该行偏差及区间"], rows, 2)


def switches():
    rows = []
    for e in ENVS:
        z = SOURCE(e, "decisions")["family"]["32"]["macro"]["contrasts"]
        for label, name in (("tte_minus_shared", "加个性化"), ("probe_shared_minus_shared", "加候选试做")):
            rows.append(
                [
                    ENV_NAMES[e],
                    name,
                    *(z[label][key] for key in ("identical", "closer", "farther", "changed_tied")),
                ]
            )
    return markdown_table(["环境", "从共享项出发", "同一改法", "变近", "变远", "换了但等距"], rows, 2)


def coverage():
    rows = []
    for e in ENVS:
        c = SOURCE(e, "coverage")["menus"]["all"]["statistics"]
        d = SOURCE(e, "decisions")["family"]["32"]["macro"]["distribution"]
        h = d["tte"]["histogram"]
        rows.append(
            [
                ENV_NAMES[e],
                sum(h),
                h[0],
                h[4],
                h[8],
                percentage(c["both_all_wrong"]),
                percentage(c["retest_no_moderate"]),
                value(c["observed_min_deviation"]),
            ]
        )
    return markdown_table(
        ["环境", "组合数", "0 次", "4 次", "8 次", "两轮全错", "无适中版", "事后最小偏差"], rows
    )


def sensitivity():
    rows = []
    z = SOURCE("web", "robust")["family"]
    for k, n in (
        ("all", "全部"),
        ("no_flags", "排除抽查存疑或错配"),
        ("no_pilot", "排除先导题"),
        ("no_shared_product", "排除合格商品重合"),
        ("no_pilot_or_shared_product", "同时排除先导与重合"),
    ):
        x = z[k]
        rows.append(
            [
                n,
                x["parents"],
                *(interval(x["deviation"][m]["tte_minus"]) for m in ("target", "probe_shared")),
            ]
        )
    return markdown_table(["购物复测子集", "原题数", "TTE 减仅目标", "TTE 减共享试做"], rows)


def methods():
    rows = []
    assert set(METHODS) == set(LABELS)
    for m in METHODS:
        costs = []
        nums = []
        for e in ENVS:
            z = result(e)[m]
            costs.append([z["cost_per_fold"][key] for key in ("target", "source_train", "source_test")])
            nums.extend([value(result(e, split="agent")[m]["deviation"]), value(z["deviation"])])
        rows.append([LABELS[m], *(f"{w}/{h}" for w, h in zip(*costs, strict=True)), *nums])
    return markdown_table(["方法", "目标", "源训练", "源测试", "购物单", "整族", "家务单", "整族"], rows)


def pairs():
    rows = []
    for a, b in combinations(AGENTS, 2):
        name = f"{a}-{b}"
        row = [name]
        for e in ENVS:
            s = SOURCE(e, "transfer")["second"]["pairs"][name]
            row.extend([*(value(s[k], 3) for k in ("absolute", "delta", "rank")), s["counts"]["variable"]])
        rows.append(row)
    return markdown_table(
        ["模型对", "购物改后", "增量", "排序", "题数", "家务改后", "增量", "排序", "题数"], rows
    )


TABLES = {
    f.__name__: f
    for f in (
        summary,
        originals,
        correlations,
        prediction,
        mae_agents,
        main_results,
        selection_by_agent,
        budgets,
        ablations,
        switches,
        coverage,
        sensitivity,
        methods,
        pairs,
    )
}


def populate(source, partial=False):
    used = set()

    def insert(match):
        name = match[1]
        if name in used:
            raise ValueError(f"Duplicate data block {name}")
        used.add(name)
        return f"<!-- data:{name} -->\n\n{TABLES[name]()}\n\n<!-- /data -->"

    out = BODY.sub(insert, source)
    if not partial and set(TABLES) != used:
        raise ValueError(f"Missing manuscript tables: {set(TABLES) - used}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    source = ARTICLE.read_text()
    expected = populate(source)
    if args.refresh:
        ARTICLE.write_text(expected)
    elif expected != source:
        raise SystemExit("Stale Chinese tables. Run paper/tte_zh_tables.py --refresh")
    print(len(TABLES), "tables match the results")
