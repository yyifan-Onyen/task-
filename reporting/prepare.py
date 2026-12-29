"""Presentation pages based solely on training data and the frozen protocol."""

from __future__ import annotations

from reporting.deck import BLUE, FAINT, INK, MUTED, SEA, Page, new, potato_case
from tgte.io import load
from tgte.study import protocol

ENVIRONMENTS = {"alfworld": "ALFWorld", "sciworld": "ScienceWorld", "webshop": "WebShop"}
MODELS = {"4b": "4B", "8b": "8B"}


def design(deck, index=3, total=10):
    page = Page(deck, "实验设计   /   各方案独立训练", "同一模型、同一道题，只改变练习的起点", index, total)
    page.text(
        43,
        128,
        873,
        30,
        "两个规模分别采集四条初始轨迹。两组选点名额逐题相同，每个可恢复的候选独立续做四次。",
        15.8,
        MUTED,
    )
    parts = [
        ("普通 GRPO", "每一组都从原题开始", "从第一步起独立完成全部操作。", INK),
        ("自主选点", "查找自己的成败分叉", "全败题尝试从中段或后段接手。", BLUE),
        ("32B 参考选点", "在原轨迹中提名位置", "只输出标签，后续动作仍由小模型生成。", SEA),
    ]
    for i, (tag, headline, sub, shade) in enumerate(parts):
        y = 177 + 62 * i
        page.line(43, y + 1, 916, y + 1, FAINT, 1)
        page.dot(53, y + 32, 9, shade)
        page.text(72, y + 12, 204, 37, tag, 16.3, shade, True)
        page.text(292, y + 12, 255, 37, headline, 16.0, INK, True)
        page.text(550, y + 12, 368, 37, sub, 14.4, MUTED)
    page.line(43, 364, 916, 364, FAINT, 1)
    page.text(
        43,
        378,
        873,
        24,
        "两组选点均须通过回放与可解性检查。连续两组全部成功则回放深度减半，提前后连续两组全败",
        14,
        INK,
    )
    page.text(
        43, 405, 873, 24, "且组内等分则退回。达到总预算的 80% 后，从下一批起一律回到原始起点。", 14, INK
    )
    plan = protocol()
    budgets = "   ·   ".join(f"{ENVIRONMENTS[k]} {s['budget']:,}" for k, s in plan["envs"].items())
    page.foot(
        "每题四条新轨迹为一组，只有新生成的动作参与 GRPO 损失", f"每次训练生成量上限为 {budgets} 个 token。"
    )
    page.note("同一模型、同一训练种子的三组共享初始权重和 LoRA 初始化。只有参考组使用 32B 的位置标签。")


def coverage(deck, data, index=4, total=10):
    page = Page(deck, "训练前试做   /   自主选点", "有多少题能从中途练习？", index, total)
    start = {(r["model"], r["env"]): r for r in data["initial"]}
    picks = [r for r in data["selection"] if r["arm"] == "self"]
    rows = []
    for r in picks:
        m, e = r["model"], r["env"]
        s = start[m, e]
        rows.append(
            [
                MODELS[m],
                ENVIRONMENTS[e],
                s["tasks"],
                s["mixed"],
                r["selected"],
                r["immediate"],
                r["recovered"],
            ]
        )
    page.table(
        ["模型", "环境", "原题", "有成有败", "采用中途起点", "首步有差异", "全败后找到起点"],
        rows,
        [75, 179, 93, 115, 137, 123, 154],
        y=130,
        rh=37,
        highlight=(4,),
        numeric=(2, 3, 4, 5, 6),
        size=15.0,
    )
    page.text(
        43,
        398,
        870,
        27,
        "“首步有差异”要求两条试做轨迹接手后第一步的动作不同，且最终回报不同。最后两列可能重叠。",
        13.5,
        MUTED,
    )
    n = sum(r["selected"] for r in picks)
    failed = sum(r["recovered"] for r in picks)
    total_tasks = sum(start[r["model"], r["env"]]["tasks"] for r in picks)
    page.foot(
        f"{total_tasks:,} 个模型与训练题组合中，{n} 个采用了中间起点，其中 {failed} 个起初四次全败",
        "有成有败并不保证存在合适的起点。判定以原环境重放和新续做的证据为准。",
    )
    page.note(
        "覆盖率以各自的训练题池大小为分母。全败题必须至少一次在新的试做中成功，才允许在中间状态接手。"
    )


if __name__ == "__main__":
    from pathlib import Path

    # This preview requires the self selections only. The final presentation
    # reads all metrics from the audited result files.
    deck = new()
    potato_case(deck, load("runs/checks/examples.json")[0])
    design(deck)
    if Path("results/preparation.json").exists():
        coverage(deck, load("results/preparation.json"))
    deck.save("runs/checks/actual-case.pptx")
