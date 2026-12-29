"""Descriptive pre-training evidence in native, editable presentation shapes."""

from __future__ import annotations

from pptx.enum.shapes import MSO_SHAPE

from reporting.deck import BLUE, FAINT, GOLD, INK, LIGHT, LIGHTMINT, MUTED, ORANGE, RED, SEA, WHITE, Page
from reporting.summary import integer, one


def chocolate(p, x, y):
    p.rect(x, y, 80, 60, "AD613E", INK, 1.8, True)
    for i in range(3):
        for j in range(2):
            left = x + 5 + i * 24
            up = y + 5 + j * 26
            p.rect(left, up, 21, 23, "97502B", "602F28", 1.1, True)
            p.line(left + 3, up + 4, left + 16, up + 4, "E8A16B", 2)
            p.line(left + 3, up + 4, left + 3, up + 16, "E8A16B", 2)
    p.rect(x - 1, y + 35, 82, 31, LIGHT, INK, 1.7, True)
    p.rect(x, y + 41, 79, 19, BLUE)
    for i in range(3):
        a = p.shape(MSO_SHAPE.DIAMOND, x + 23 + i * 13, y + 46, 9, 9, WHITE)
        a.name = "包装纹样"


def shopping(p, x, y):
    p.oval(x + 24, y, 31, 39, None, INK, 2.4)
    shape = p.shape(MSO_SHAPE.TRAPEZOID, x + 1, y + 15, 78, 55, LIGHTMINT, INK, 2)
    shape.adjustments[0] = 0.12
    p.line(x + 9, y + 61, x + 71, y + 61, SEA, 2)
    p.dot(x + 24, y + 22, 6, INK)
    p.dot(x + 55, y + 22, 6, INK)
    p.line(x + 24, y + 15, x + 24, y + 22, INK, 2)
    p.line(x + 55, y + 15, x + 55, y + 22, INK, 2)
    tip = p.rect(x + 48, y + 27, 38, 21, GOLD, INK, 1.5, True)
    tip.rotation = 19
    p.dot(x + 55, y + 33, 5, WHITE, INK)
    p.line(x + 55, y + 22, x + 55, y + 33, INK, 1.3)
    p.line(x + 63, y + 33, x + 78, y + 38, ORANGE, 2)
    p.line(x + 62, y + 38, x + 72, y + 41, ORANGE, 2)


def contrasting_examples(deck, cases, index, total):
    sci = one(cases, env="sciworld")
    shop = one(cases, env="webshop")
    assert sci["train_id"] == "boil/11" and shop["train_id"] == "7060"
    assert sci["decision"]["wins"] == 1 and not any(r["success"] for r in sci["original"])
    assert sci["decision"]["depth"] == 15 and shop["decision"]["depth"] == 2
    assert {
        a: r for a, r in zip(shop["decision"]["first_actions"], shop["decision"]["rewards"], strict=True)
    } == {
        "click[7.5 us]": 0.75,
        "click[7.5]": 1.0,
    }
    page = Page(
        deck,
        "训练题示例   /   ScienceWorld 与 WebShop · 4B",
        "全败题还有机会吗？部分得分有何用？",
        index,
        total,
    )
    for block, (example, name, intro, shade, icon) in enumerate(
        [
            (
                sci,
                "ScienceWorld    /    加热巧克力",
                "起初四次都失败。回放了 15 步后，还能操作 15 步。",
                BLUE,
                chocolate,
            ),
            (
                shop,
                "WebShop    /    选择便鞋尺码",
                "搜索并打开同一件商品后，模型需要自己选择尺码。",
                SEA,
                shopping,
            ),
        ]
    ):
        y = 131 + 153 * block
        icon(page, 51, y + 31)
        page.text(159, y, 688, 30, name, 16, shade, True)
        page.text(159, y + 33, 744, 26, intro, 14.5, INK)
        page.text(159, y + 70, 122, 25, "续做回报", 14, MUTED)
        for j, value in enumerate(example["decision"]["rewards"]):
            x = 278 + j * 80
            color = SEA if value == 1 else MUTED
            page.rect(x, y + 66, 66, 34, LIGHTMINT if value == 1 else "E8ECF2", rounding=True)
            page.text(x, y + 65, 66, 34, f"{value:.2f}", 14, color, True, "center")
        wins = example["decision"]["wins"]
        page.text(622, y + 64, 230, 36, f"{wins} / 4  完整成功", 15.5, INK, True)
        desc = (
            "三条轨迹都先查看碗，之后只有一条完成了任务。"
            if block == 0
            else "选择“7.5”的两次得满分，选择“7.5 us”的两次得 0.75 分。"
        )
        page.text(159, y + 108, 731, 26, desc, 13.5, MUTED)
        if block == 0:
            page.line(43, y + 144, 917, y + 144, FAINT, 1)
    page.foot(
        "全败题需要一次成功的续做。训练时还保留原环境给出的部分分。",
        "同一首步也可能得到不同结果。选择起点时用回报差作线索，评测时只按完整成功计数。",
    )
    page.note(
        "两个例子来自训练集 boil/11 与 7060。初始轨迹、回放、四次续做和最终得分见 results/examples.json。"
    )


def preparation_cost(deck, data, index, total):
    a = data["initial"]
    calls = sum(r["selector_calls"] for r in a)
    inp = sum(r["selector_input_tokens"] for r in a)
    out = sum(r["selector_output_tokens"] for r in a)
    totals = {
        arm: {
            k: sum(r[k] for r in data["selection"] if r["arm"] == arm)
            for k in (
                "slots",
                "selected",
                "immediate",
                "recovered",
                "active",
                "uniform_wins",
                "probes",
                "probe_tokens",
                "rejected",
            )
        }
        for arm in ("self", "reference")
    }
    assert calls == totals["self"]["slots"] == totals["reference"]["slots"]
    p = Page(
        deck, "参考组   /   Qwen3-32B-AWQ 只提名位置", "两组采用的起点数接近，练习内容有差别", index, total
    )
    p.text(
        43,
        125,
        871,
        29,
        f"两组各有 {integer(calls)} 个候选名额。经回放检查，自主组做了 {integer(totals['self']['probes'])} 次试做，参考组做了 {integer(totals['reference']['probes'])} 次。",
        15,
        MUTED,
    )
    for k, (name, shade) in enumerate([("自主选点", BLUE), ("32B 选点", SEA)]):
        p.dot(690 + k * 118, 175, 9, shade)
        p.text(704 + k * 118, 160, 98, 29, name, 13, shade, True)
    p.text(43, 159, 525, 31, "在采用的起点中按题计数", 13, MUTED, True)
    rows = [
        ("selected", "全部采用"),
        ("immediate", "首步动作与回报均不同"),
        ("uniform_wins", "四次续做都成功"),
        ("recovered", "初始四次全败，续做成功"),
    ]
    scale = 544 / max(t["selected"] for t in totals.values())
    for i, (key, label) in enumerate(rows):
        y = 198 + i * 55
        p.line(43, y - 5, 916, y - 5, FAINT, 0.65)
        p.text(43, y, 235, 41, label, 14.4, INK, True)
        for j, (arm, shade) in enumerate([("self", BLUE), ("reference", SEA)]):
            n = totals[arm][key]
            start = y + 4 + j * 19
            w = n * scale
            p.rect(286, start, w, 12.5, shade)
            p.text(297 + w, start - 7, 65, 25, integer(n), 13.5, shade, True)
    p.text(
        43,
        412,
        876,
        27,
        "各行可重叠。自主组选到更多首步有差异的位置，参考组从更多起初全败的题里找到了起点。",
        13.5,
        MUTED,
    )
    larger = totals["reference"]["probe_tokens"]
    smaller = totals["self"]["probe_tokens"]
    p.foot(
        f"试做另外生成了 {integer(smaller)} 个 token（自主组）和 {integer(larger)} 个 token（参考组）",
        f"32B 共调用 {integer(calls)} 次，输入 {integer(inp)} 个 token、输出 {integer(out)} 个 token。所有提名只在参考组使用。",
    )
    p.note(
        "两组的候选名额逐题相等。回放检查淘汰自主组 %d 个和参考组 %d 个候选。选点准备在三个训练种子之间复用。"
        % (totals["self"]["rejected"], totals["reference"]["rejected"])
    )


def replay_checks(deck, qa, index, total):
    p = Page(deck, "可靠性   /   独立原生环境复查", "起点能否逐步复现？", index, total)
    rows = []
    for env, label in [("alfworld", "ALFWorld"), ("sciworld", "ScienceWorld"), ("webshop", "WebShop")]:
        original = qa[f"{env}_train"]
        chosen = qa[f"{env}_starts"]
        rows.append(
            [
                label,
                integer(original["episodes"]),
                (integer(original["mismatches"]), RED if original["mismatches"] else INK),
                integer(chosen["episodes"]),
                integer(chosen["steps_until_first_difference"]),
                integer(chosen["mismatches"]),
            ]
        )
    p.table(
        ["环境", "初始轨迹", "轨迹有差异", "采用起点", "复查动作", "起点有差异"],
        rows,
        [208, 134, 148, 121, 125, 140],
        y=130,
        rh=38,
        highlight=(5,),
        numeric=range(1, 6),
    )
    issue = qa["sciworld_train"]["types"]
    p.text(43, 298, 829, 26, "ScienceWorld 的差异都出现在观察文本", 16, INK, True)
    p.text(
        43,
        335,
        874,
        28,
        f"其中 {issue['numbered_menu']} 条涉及编号消歧菜单，另有 {issue['other_observation']} 条为其他观察差异。比较到首次不一致就停止。",
        14.3,
        MUTED,
    )
    p.text(
        43,
        369,
        876,
        28,
        "候选需通过完整前缀核对。训练时一旦恢复失败，该题就改从原始起点开始。",
        14.3,
        MUTED,
    )
    p.text(
        43,
        403,
        876,
        28,
        "ALFWorld 另核对了按具体容器区分的命令缓存。修正前的试跑已排除，两种规模均重新采集。",
        13.5,
        MUTED,
    )
    selected = sum(int(r[3].replace(",", "")) for r in rows)
    restored = sum(int(r[4].replace(",", "")) for r in rows)
    assert all(r[-1] == "0" for r in rows)
    p.foot(
        f"两种规模和两组选点共 {selected} 个已采用起点，本次独立复查的 {integer(restored)} 步全部匹配",
        "含不同方案选择的相同位置。复查通过不能保证动态模拟器每次重置都相同，训练时仍逐步核对。",
    )
    p.note("初始轨迹复查覆盖 6,912 条轨迹。新起点复查独立于每次训练时的实时验证，统计按方案累计。")


def return_episode(deck, story, index, total):
    """First observed rollback in a real training group, shown chronologically."""
    p = Page(
        deck,
        "课程实例   /   ALFWorld · 8B 参考组",
        "连续两组全胜后，为什么又退回原来的位置？",
        index,
        total,
    )
    visits = story["history"][:4]
    assert [r["start"] for r in visits] == [27, 27, 13, 13]
    assert [r["event"] for r in visits] == ["continue", "advance", "continue", "rollback"]
    assert [r["wins"] for r in visits] == [4, 4, 0, 0]
    assert all(r["advantages"] == [0.0] * 4 for r in visits)
    p.text(
        43, 119, 875, 32, "任务是把一张信用卡放到茶几上。下图按同一道训练题的四次访问排列。", 15.6, MUTED
    )
    for x, kind, headline, sub in [
        (43, "card", "回放 27 步，到了梳妆台", "两组共八次，模型都先拿了信用卡。"),
        (494, "watch", "回放 13 步，打开了抽屉", "只看到手表，两组共八次都先拿了它。"),
    ]:
        if kind == "card":
            p.rect(x + 3, 177, 71, 47, WHITE, INK, 1.8, True)
            p.rect(x + 11, 166, 71, 47, LIGHTMINT, INK, 1.8, True)
            p.rect(x + 12, 176, 69, 9, SEA)
            p.rect(x + 20, 191, 13, 9, GOLD, INK, 1, True)
            for i in range(3):
                p.line(x + 41 + i * 12, 200, x + 48 + i * 12, 200, INK, 1.9)
        else:
            p.rect(x + 23, 163, 26, 65, GOLD, INK, 1.8, True)
            p.rect(x + 56, 189, 6, 12, LIGHT, INK, 1.6, True)
            p.oval(x + 11, 170, 50, 50, WHITE, INK, 2)
            p.oval(x + 16, 175, 40, 40, LIGHT, BLUE, 1.2)
            p.line(x + 36, 195, x + 36, 182, INK, 2)
            p.line(x + 36, 195, x + 47, 201, INK, 2)
            p.dot(x + 36, 195, 5, ORANGE)
        p.text(x + 99, 167, 325, 29, headline, 16.9, INK, True)
        p.text(x + 99, 201, 325, 28, sub, 13.7, MUTED)
    p.line(43, 244, 917, 244, FAINT, 1)
    p.line(106, 308, 847, 308, "B0C0D4", 1.3, True)
    for j, r in enumerate(visits):
        x = 145 + j * 223
        shade = SEA if r["wins"] else RED
        p.text(x - 99, 258, 198, 28, f"批号 {r['iteration']}", 13.5, MUTED, True, "center")
        p.dot(x, 308, 18, shade)
        p.text(
            x - 101, 323, 202, 36, "4 / 4 成功" if r["wins"] else "0 / 4 成功", 19.1, shade, True, "center"
        )
        result = {"continue": "保持", "advance": "提前至", "rollback": "退回至"}[r["event"]]
        p.text(x - 99, 364, 198, 31, f"{result} {r['after']} 步", 15.6, INK, True, "center")
        p.text(x - 99, 397, 198, 26, f"组内回报全为 {int(r['rewards'][0])}", 13.1, MUTED, False, "center")
    p.foot(
        "这道题触发了一次提前、一次退回，四组共 16 次尝试的优势均为零",
        "同一批中的其他题仍然可以推动更新。一次课程调整本身无法说明策略获得了学习信号。",
    )
    p.note(
        f"来自 8B 参考组、种子 {story['seed']} 的第一次实际退回。训练题 {story['task_id']}。梳妆台上出现两张信用卡。第 13 步只看见手表，四个成员在两组中都拿起了手表，最终均未完成任务。这里仅展示规则行为，不作测试效果推断。"
    )
