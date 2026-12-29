"""Generate an offline, single-file report from the replay-checked aggregates."""

import argparse
from html import escape
from pathlib import Path

from tgte.core import read
from tgte.evolve import METHODS

STYLE = """
*{box-sizing:border-box}body{margin:auto;padding:30px 20px 70px;max-width:1060px;
font:16px/1.7 system-ui,sans-serif;font-variant-numeric:tabular-nums;color:#142936;background:#f8f9f6}
header{border-top:5px solid #126b57;padding-top:12px}small{color:#425768;letter-spacing:.03em}
h1{font-size:clamp(23px,4vw,36px);line-height:1.35;margin:12px 0}
h2{font-size:21px;margin:34px 0 8px}p{margin:8px 0 14px;max-width:880px}
details{border-bottom:1px solid #cfdad8;padding:10px 0}summary{cursor:pointer;color:#004e41;font-weight:650}
div.table{overflow:auto;background:white}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
td,th{padding:9px 13px;text-align:right;border-bottom:1px solid #dfe7e3}
th{background:#e8f0ed;color:#324851}td:first-child,th:first-child{text-align:left}
tr:hover td{background:#edf5ee}b{color:#095744}footer{margin-top:24px;color:#425768;overflow-wrap:anywhere}
.track{height:20px;position:relative;min-width:132px;background:linear-gradient(to right,transparent 49.6%,#6b7f89 49.6%,#6b7f89 50.4%,transparent 50.4%)}
.bar,.point{position:absolute;background:#126b57;top:8px;height:4px;border-radius:4px}
.point{top:5px;height:10px;width:10px;transform:translateX(-5px);border-radius:50%}
"""


def table(headers, rows):
    return (
        '<div class="table"><table><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in headers)
        + (
            "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows)
            + "</tbody></table></div>"
        )
    )


def perc(x):
    return f"{100 * x:.1f}%"


def point(x):
    return f"{100 * x:+.1f}"


def ci(z):
    lo, hi = z["ci95"]
    return f"{point(z['estimate'])} [{point(lo)}, {point(hi)}]"


def forest(title, pairs):
    bound = max(0.1, max(abs(n) for _, v in pairs for n in v["ci95"])) * 1.12
    scale = 50 / bound
    rows = []
    for label, z in pairs:
        lo, hi = z["ci95"]
        v = z["estimate"]
        color = "#126b57" if lo > 0 or hi < 0 else "#667c8d"
        mark = (
            f'<div class="track"><span class="bar" style="background:{color};left:{50 + lo * scale}%;width:{(hi - lo) * scale}%"></span>'
            f'<span class="point" style="background:{color};left:{50 + v * scale}%"></span></div>'
        )
        rows.append((label, ci(z), mark))
    return table((title, "差值及 95% 区间（百分点）", "左负　｜　右正"), rows)


def render(out):
    data = read(out / "summary.json")
    diag = read(out / "diagnostics.json")
    audit = read(out / "replay.json")["replayed"]
    policies = data["models"]
    names = {"4b": "4B", "4b-lora": "4B + LoRA", "8b": "8B", "8b-lora": "8B + LoRA"}
    headline = data["by_seed_mean"]["lora"]
    blocks = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1"><title>TGTE · WebShop</title>',
        "<style>" + STYLE + "</style><body><header><small>WebShop　/　TGTE　/　Qwen3</small>",
        "<h1>改题后，哪种方法让模型更难成功？</h1>",
        f"<p>两种 LoRA 策略的题内平均值显示，无规则 TGTE 的成功率降幅为 <b>{ci(headline['drop']['TGTE w/o rules'])}</b> 个百分点。扣除冗余对照后的净降幅为 <b>{ci(headline['net_drop']['TGTE w/o rules'])}</b> 个百分点。</p></header>",
        "<h2>原题与筛选后的主实验</h2>",
        "<p>60 道题，每个版本作答 8 次。没有改法通过筛选的题沿用原题得分。点击模型名称可查看各组的置信区间和全零题处理。</p>",
        table(
            ("模型", "原题", "冗余", "仅题面", "仅订单", "自由改题", "无规则 TGTE"),
            [
                (names[m], *[perc(s[a]["success"]["estimate"]) for a in ("Seed", "Redundant", *METHODS)])
                for m, s in policies.items()
            ],
        ),
    ]
    for m, s in policies.items():
        rows = []
        for a in METHODS:
            z = data["quality"][a]
            rows.append(
                (
                    a,
                    z["edited"],
                    len(z["all_B_zero_ids"]),
                    ci(s[a]["drop"]),
                    ci(z["metrics"][m]["drop_without_joint_zeros"]),
                )
            )
        blocks.append(
            f"<details><summary>Qwen3-{names[m]} 按题配对降幅</summary>"
            + table(("方法", "改题数", "四组全零", "降幅（百分点）", "全零计零后"), rows)
            + "</details>"
        )
    blocks.extend(
        [
            "<h2>轨迹定位带来了多少额外降幅？</h2>",
            "<p>同一份可解菜单直接取第一名，不再根据 32B 的降幅筛选。正值表示决定证据定位产生更大的降幅。中线为零，灰色区间包含零。每张表独立缩放。</p>",
        ]
    )
    for name in ("lora", "all"):
        stats = data["by_seed_mean"][name]
        rows = list(stats["decision_minus"].items())
        block = forest("决定证据定位减去对照", rows)
        label = "两个 LoRA 策略" if name == "lora" else "全部四个策略"
        blocks.append(
            "<details "
            + ("open" if name == "lora" else "")
            + f"><summary>{label}的题内平均</summary>"
            + block
            + f"<p>完整轨迹相对仅订单的额外降幅为 {ci(stats['trajectory_minus_outcome'])} 个百分点。</p></details>"
        )
    checks = headline["no_joint_zero_credit"]
    zero = {arm: len(stats["all_B_zero_ids"]) for arm, stats in data["quality"].items()}
    blocks.append(
        f"<h2>全零题会影响结论吗？</h2><p>49 道有可选改法的题中，决定证据定位有 {zero['decision-evidence']} 道被四个独立策略全部答错，随机定位有 {zero['random']} 道，始终选详情有 {zero['always-detail']} 道。将这些改法的降幅记为零，保留 60 道原题作为分母，重新计算两个 LoRA 策略的题内平均差值。</p>"
    )
    blocks.append(forest("全零改法不计降幅", list(checks.items())))
    blocks.append(
        "<p>全零题反映本次采样没有观察到成功。它们已通过程序可达性检验，但仍需复核题意。该分析不改变冻结清单。</p>"
    )
    blocks.append(
        "<h2>相同合格商品的 20 组配对</h2><p>每题的两种改法在全库中留下相同商品。两边指定的短语不同，差异仍可能与用词相关。</p>"
    )
    blocks.append(
        table(
            ("模型", "标题组成功", "详情组成功", "标题减详情（百分点）", "两边均零的题数"),
            [
                (
                    names[m],
                    s["list"]["wins"],
                    s["detail"]["wins"],
                    ci(s["list_minus_detail"]),
                    s["both_zero"],
                )
                for m, s in data["matched"].items()
            ],
        )
    )
    blocks.append("<small>每模型每组共 160 次作答。</small><h2>空改误判与成本</h2>")
    blocks.append(
        table(
            ("重复次数", "要求少成功", "合格原题数", "误判题数", "实测误判率", "二项模型最坏值"),
            [
                (
                    n["n"],
                    n["m"],
                    n["eligible"],
                    n["false_positives"],
                    perc(n["rate"]["estimate"]),
                    perc(z["rate"]),
                )
                for n, z in zip(diag["empirical_null"], data["null"], strict=True)
            ],
        )
    )
    cost = data["cost_per_accepted_edit"]
    blocks.append(
        f"<p>32B 各组共筛出 {data['distinct_accepted']} 个不同候选。每个通过的候选分摊 {cost['episodes']:.1f} 次作答，约 {cost['gpu_seconds'] / 60:.1f} 单卡分钟，含交互等待，不计加载、独立评测、空改和回放。</p>"
    )
    blocks.append(
        f"<footer>冻结 {data['versions']} 个版本，回放 {audit['eval']:,} 条独立评测轨迹。区间按题重抽 10,000 次，未覆盖训练种子波动。使用公开的短语与价格评分，非原生排行榜分数。<br>题池 SHA-256　{escape(data['pool_sha256'])}</footer></body></html>"
    )
    return "\n".join(blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    (folder / "index.html").write_text(render(folder))
