"""Reproduce the LinkTask tables from the published summaries and per-group CSV."""

import argparse
import csv
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

from tgte.core import N, digest, load_spec, read, write
from tgte.link_pool import RESULT
from tgte.link_stats import paired
from tgte.study import control

POLICIES = ("4b", "8b-lora", "32b", "granite")
LABELS = {
    "4b": "Qwen3-4B",
    "8b-lora": "Qwen3-8B + LoRA",
    "32b": "Qwen3-32B-AWQ",
    "granite": "Granite 3.3 8B Instruct",
}
ARMS = ("separate", "join", "loose", "split", "link")


def legacy():
    """The 246 variants in GOAL include a redundant copy of each original."""
    pool = load_spec(Path("results/expanded/frozen.json"))
    counts = {}
    for model in ("4b", "8b", "8b-lora"):
        aggregate = defaultdict(Counter)
        for file in sorted(Path("runs/tgte/expanded/eval", model).glob("*.json")):
            for r in read(file)["rows"]:
                aggregate[(r["task"]["id"], digest(r["edit"]))][r["ok"]] += 1
        assert len(aggregate) == len(pool["variants"]) and all(
            sum(v.values()) == N for v in aggregate.values()
        )
        counts[model] = {k: v[True] for k, v in aggregate.items()}
    versions = []
    for v in pool["variants"]:
        t, e = v["task"], v["edit"]
        if e and counts["8b"][t["id"], digest(None)] >= 4:
            versions.append(
                dict(
                    id=t["id"],
                    field=e["field"],
                    redundant=e == control(t),
                    wins={m: c[t["id"], digest(e)] for m, c in counts.items()},
                )
            )
    result = {}
    for name, subset in [("all", versions), ("nonredundant", [v for v in versions if not v["redundant"]])]:
        result[name] = {}
        for m in counts:
            w = np.array([v["wins"][m] for v in subset])
            result[name][m] = dict(
                n=len(w),
                zero=int(sum(w == 0)),
                partial=int(sum((w > 0) & (w < N))),
                perfect=int(sum(w == N)),
                middle=int(sum((w >= 2) & (w <= 6))),
            )
    write(RESULT / "previous.json", dict(summary=result, versions=versions))
    return result


def compare_subsets():
    spec = load_spec(RESULT / "main/frozen.json")
    groups = [g["group"] for g in spec["groups"]]
    pilot = {g["group"] for g in load_spec(RESULT / "pilot/frozen.json")["groups"]}
    flagged = {
        line.split("|")[2].strip()
        for line in (RESULT / "inspection.md").read_text().splitlines()
        if line.startswith("| ") and line[2].isdigit()
    }
    assert flagged.issubset(groups) and len(flagged) == 25 and len(pilot) == 20
    with (RESULT / "main/scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    rates = {(r["policy"], r["group"], r["arm"]): int(r["success"]) / N for r in rows}
    assert len(rows) == len(rates) == len(groups) * 6 * len(POLICIES)
    result = {}
    for label, excluded in [("all", set()), ("outside_pilot", pilot), ("without_flagged", flagged)]:
        names = [g for g in groups if g not in excluded]
        scores = {
            a: np.array([[rates[m, g, a] for m in POLICIES] for g in names])
            for a in ("separate-1", "separate-2", "join", "loose", "split", "link")
        }
        scores["separate"] = scores.pop("separate-1") * scores.pop("separate-2")
        avg = {a: x.mean(axis=1) for a, x in scores.items()}
        zero = avg["link"] == 0
        result[label] = dict(
            n=len(names),
            groups=names,
            rates={a: float(x.mean()) for a, x in avg.items()},
            differences=paired(avg, zero),
            all_zero=int(sum(zero)),
            models={
                m: paired({a: x[:, i] for a, x in scores.items()}, zero) for i, m in enumerate(POLICIES)
            },
        )
    primary = read(RESULT / "main/summary.json")
    assert result["all"]["differences"] == primary["mean_differences"]
    write(RESULT / "main/sensitivity.json", result)
    return result


def points(x):
    return (Decimal(str(x)) * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def pct(x):
    return f"{points(x)}%"


def contrast(d):
    lo, hi = d["ci95"]
    return f"{points(d['estimate'])} [{points(lo)}, {points(hi)}]"


def cost_summary():
    cost = Counter()
    for entry in read(RESULT / "screen.json").values():
        cost.update(entry["cost"])
    return cost


def report():
    summary = read(RESULT / "main/summary.json")
    replay = read(RESULT / "main/replay.json")
    assert replay["replayed"]["episodes"] == sum(m["cost"]["episodes"] for m in summary["models"].values())
    assert replay["replayed"]["steps"] == sum(m["cost"]["steps"] for m in summary["models"].values())
    subsets = compare_subsets()
    previous = read(RESULT / "previous.json")["summary"]
    navigation = read(RESULT / "main/navigation.json")
    lines = [
        "# WebShop 主实验 · 60 组",
        "",
        "[冻结任务](frozen.json) · [逐组成绩](scores.csv) · [统计与模型版本](summary.json) · [回放核验](replay.json) · [敏感性分析](sensitivity.json) · [实验方法](../protocol.md)",
        "",
        "[结论与局限](../README.md) · [固定订单重评](regraded.json)",
        "",
        "各模型每组、每版本作答 8 次。Separate 为两道原题独立复测的成功率乘积，先在组内求积再平均。差值均以百分点表示，正值表示 Link 更难。方括号为按组有放回重采样 10,000 次的 95% 区间。",
        "",
        "| 固定策略 | Separate | Join | Loose | Split | Link | Loose − Link | Split − Link |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in (*POLICIES, "mean"):
        if m == "mean":
            r = summary["mean_rates"]
            d = summary["mean_differences"]
            name = "四模型组内均值"
        else:
            entry = summary["models"][m]
            r = entry["rates"]
            d = entry["differences"]
            name = LABELS[m]
        lines.append(
            "| "
            + " | ".join(
                [name, *(pct(r[a]) for a in ARMS), contrast(d["loose-link"]), contrast(d["split-link"])]
            )
            + " |"
        )
    lines += [
        "",
        "## 对零分题与选题偏差的检查",
        "",
        "全零指同一组的四个模型共 32 次 Link 均无成功记录。校正列将这些组的差值记作 0，保留原分母。标题疑点见[复核记录](../inspection.md)。",
        "",
        "| 样本 | 组数 | 全零 | Loose − Link | 校正后 | Split − Link | 校正后 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, label in [("all", "全部"), ("outside_pilot", "未用于先导"), ("without_flagged", "剔除标题疑点")]:
        v = subsets[k]
        d = v["differences"]
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    str(v["n"]),
                    str(v["all_zero"]),
                    *(
                        contrast(d[a])
                        for a in (
                            "loose-link",
                            "loose-link-zero-adjusted",
                            "split-link",
                            "split-link-zero-adjusted",
                        )
                    ),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "全零组为 " + ("、".join(summary["all_zero"]) or "无") + "。",
        "",
        "## Link 的难度和失败原因",
        "",
        "前三列按 60 组计数。后四列按 480 次作答计数，未完成优先于单件错误，只有每件都合格才归为超总价。",
        "",
        "| 模型 | 0/8 | 1–7/8 | 8/8 | 成功 | 买错 | 超总价 | 未完成 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cost = Counter()
    for m in POLICIES:
        entry = summary["models"][m]
        diff = entry["difficulty"]["link"]
        counts = entry["outcomes"]["link"]
        cost.update(entry["cost"])
        values = [diff[k] for k in ("zero", "partial", "perfect")] + [
            counts.get(k, 0) for k in ("success", "wrong_item", "over_total", "incomplete")
        ]
        lines.append("| " + " | ".join([LABELS[m], *map(str, values)]) + " |")
    lines += [
        "",
        "## 导航检查",
        "",
        "每格依次列出未完成数和其中末尾连续三次相同操作、页面不变的次数。每格共 480 次作答。[逐项统计](navigation.json)",
        "",
        "| 模型 | Join | Loose | Split | Link |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in POLICIES:
        cells = [
            f"{navigation[m][a].get('incomplete', 0)} / {navigation[m][a].get('repeated_no_effect', 0)}"
            for a in ARMS[1:]
        ]
        lines.append("| " + " | ".join([LABELS[m], *cells]) + " |")
    lines += [
        "",
        "## 固定订单后改用另一版本的评分",
        "",
        "每格是 480 次作答中的成功数。前三列把其他题面的实际订单按 Link 规则重评，第四列为 Link 实测。最后一列把同一批 Link 订单改按 Split 规则重评。此检查不改变任何动作，不能替代在另一题面重新采样。",
        "",
        "| 模型 | Join 按 Link 评分 | Loose 按 Link 评分 | Split 按 Link 评分 | Link 原分 | Link 按 Split 评分 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in POLICIES:
        cells = [navigation[m][a]["passes_link"] for a in ("join", "loose", "split", "link")]
        cells.append(navigation[m]["link"]["passes_split"])
        lines.append("| " + " | ".join([LABELS[m], *map(str, cells)]) + " |")
    lines += [
        "",
        "## 和旧版单处改题的描述性比较",
        "",
        "旧版对 42 道原题采用 8B 至少成功 4 次的门槛，含同一道原题的多种改法。这里列出共同测过的模型，样本和提示不同，不能将差值解释成因果效应。[原始计数](../previous.json)",
        "",
        "| 模型 | 集合 | 0/8 | 1–7/8 | 8/8 |",
        "|---|---|---:|---:|---:|",
    ]
    for m in ("4b", "8b-lora"):
        for key, label in [
            ("all", "旧版 246 个版本"),
            ("nonredundant", "旧版排除冗余后 204 个版本"),
            ("link", "Link 60 组"),
        ]:
            x = summary["models"][m]["difficulty"]["link"] if key == "link" else previous[key][m]
            lines.append(
                "| "
                + " | ".join(
                    [
                        LABELS[m],
                        label,
                        *(pct(x[k] / x.get("n", 60)) for k in ("zero", "partial", "perfect")),
                    ]
                )
                + " |"
            )
    lines += ["", "## 成本和回放", ""]
    for label, c in [("原题筛选", cost_summary()), ("独立评测", cost)]:
        lines.append(
            f"- {label}共 {c['episodes']:,} 次作答，{c['input_tokens']:,} 输入和 {c['output_tokens']:,} 输出 token，{c['seconds'] / 3600:.3f} 单卡小时。每组摊销 {c['episodes'] / 60:.1f} 次作答、{c['input_tokens'] / 60:,.0f} 输入和 {c['output_tokens'] / 60:,.0f} 输出 token、{c['seconds'] / 60:.1f} 单卡秒。"
        )
    lines += [
        f"- 回放 {replay['replayed']['episodes']:,} 条完整轨迹、{replay['replayed']['steps']:,} 次动作和 {replay['replayed']['purchases']:,} 笔购买，页面和记录一致。",
        "- 计时为完成的推理批次墙钟时间之和，含模拟器交互。原题筛选计入此前 480 次原题记录，不含另列的先导、废弃试跑、启动和核验耗时。",
        "",
    ]
    (RESULT / "main/README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--legacy", action="store_true")
    args = p.parse_args()
    if args.legacy:
        print(legacy())
    else:
        report()
