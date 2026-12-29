"""Generate an editable presentation from audited results. No example outcome data."""

from __future__ import annotations

import argparse
from math import ceil
from pathlib import Path

from reporting.cases import contrasting_examples, preparation_cost, replay_checks, return_episode
from reporting.deck import BLUE, FAINT, INK, LIGHT, MUTED, RED, SEA, Page, new, potato_case
from reporting.prepare import coverage, design
from reporting.summary import ENV, Study, bounds, integer, one, pct, pp


def tint(change):
    return SEA if change > 0.00005 else (RED if change < -0.00005 else MUTED)


def start(deck, s):
    p = Page(
        deck,
        "从成败轨迹选择起点   /   Qwen3 · TRL GRPO",
        "从中途练习，能让模型从头做得更好吗？",
        1,
        s.slide_pages,
    )
    rows = []
    for m, e in s.cells:
        rates = [s.rate(m, e, a)["success"] for a in ["base", "baseline", "self", "reference"]]
        diff = s.effect(m, e)["delta"]
        rows.append(
            [m.upper(), ENV[e], s.eval_size(e), *[pct(v, 2) for v in rates], (pp(diff), tint(diff))]
        )
    p.table(
        ["模型", "未见任务", "题数", "原版", "普通 GRPO", "自主选点", "32B 选点", "自主 − 普通"],
        rows,
        [65, 154, 73, 101, 132, 110, 111, 130],
        y=130,
        rh=37,
        highlight=(5, 7),
        numeric=range(2, 8),
        size=14.9,
    )
    p.text(
        43,
        397,
        875,
        29,
        "各方案都从第一步开始贪心作答。训练后成功率取三个训练种子的均值，最右列的单位为百分点。",
        13.5,
        MUTED,
    )
    d = s.principal
    p.foot(
        f"六项等权平均，自主相对普通 GRPO 的成功率差为 {pp(d['delta'])} 个百分点",
        f"配对任务的 95% 区间为 {bounds(d['ci'])} 个百分点。{s.uncertainty()}",
    )
    p.note(
        f"全部 54 次训练均使用最终检查点。原版指未后训练的基础指令模型。六项等权下，普通 GRPO 为 {pct(d['right'], 2)}，自主组为 {pct(d['left'], 2)}。每项的完整精度可在 results/success.csv 中复核。"
    )


def forest(deck, s):
    p = Page(
        deck,
        "主要比较   /   成功率差与不确定性",
        "差异有多大？哪些结果在不同种子下同向？",
        7,
        s.slide_pages,
    )
    rows = [*s.principal_cells, s.principal]
    names = [s.effect_name(r) for r in s.principal_cells] + ["六项等权平均"]
    span = 2 * max(2, ceil(100 * max(abs(v) for r in rows for v in r["ci"]) / 2))
    stop = 571
    left = 254

    def x(v):
        return left + (stop - left) * (0.5 + v * 50 / span)

    p.text(
        43,
        122,
        871,
        26,
        "自主选点减普通 GRPO，单位为百分点。短线表示按题分层配对抽样的 95% 区间。",
        14,
        MUTED,
    )
    p.text(43, 154, 169, 22, "模型与环境", 12.6, MUTED, True)
    p.text(603, 154, 75, 22, "均值差", 12.6, MUTED, True, "right")
    p.text(684, 154, 153, 22, "95% 区间", 12.6, MUTED, True, "right")
    p.text(843, 154, 73, 22, "更高种子", 12.6, MUTED, True, "right")
    p.rect(42, 386, 876, 35, LIGHT)
    for t in [-span, -span // 2, 0, span // 2, span]:
        u = x(t / 100)
        p.line(u, 182, u, 418, INK if t == 0 else FAINT, 1.3 if t == 0 else 0.7)
        p.text(u - 27, 153, 54, 23, str(t).replace("-", "−"), 12, MUTED, False, "center")
    p.line(42, 180, 918, 180, INK, 1)
    p.line(42, 283, 918, 283, FAINT, 1)
    for i, (name, r) in enumerate(zip(names, rows, strict=True)):
        y = 198 + 34 * i
        color = BLUE if i == 6 else tint(r["delta"])
        p.text(46, y - 15, 194, 30, name, 14.4, INK, True)
        a, b = map(x, r["ci"])
        p.line(a, y, b, y, color, 2)
        p.line(a, y - 4, a, y + 4, color, 1.35)
        p.line(b, y - 4, b, y + 4, color, 1.35)
        p.dot(x(r["delta"]), y, 10 if i == 6 else 8, color)
        p.text(588, y - 16, 89, 31, pp(r["delta"]), 14.5, color, True, "right")
        p.text(683, y - 16, 155, 31, bounds(r["ci"]), 13, INK, i == 6, "right")
        wins = f"{r['positive_seeds']} / 3" if i < 6 else "—"
        p.text(842, y - 16, 71, 31, wins, 13.4, INK, False, "right")
    pos = sum(d["positive_seeds"] == 3 for d in s.principal_cells)
    neg = sum(d["seed_range"][1] < 0 for d in s.principal_cells)
    p.foot(
        f"三个种子都更高的组合有 {pos} 个，都更低的有 {neg} 个",
        f"同时重抽配对种子与任务后，等权平均差的 95% 区间为 {bounds(s.principal['joint_ci'])} 个百分点。",
    )
    p.note(
        "每一次自助抽样都在层内有放回抽题，两个方案与所有种子共用相同的题。重复 20,000 次。三次随机种子共享选点结果，不能衡量重新采集轨迹造成的不确定性。区间未经多重比较修正。"
    )


def exposure(deck, s):
    p = Page(
        deck,
        "练习机会   /   同一题、同一路径、同一步",
        "接手位置的决定，模型真的练得更多吗？",
        8,
        s.slide_pages,
    )
    p.text(
        43,
        125,
        869,
        26,
        "固定自主组选出的 308 个位置，逐条查找相同的动作与观察。每十万训练 token 计一次频率。",
        14,
        MUTED,
    )
    rows = []
    for m, e in s.cells:
        terms = [
            s.frequency(m, e, a, k) for k in ("encounters", "with_signal") for a in ("baseline", "self")
        ]
        active = s.signal_change(m, e)
        rows.append(
            [
                m.upper(),
                ENV[e],
                *[f"{v:.1f}" for v in terms],
                (f"{active:+.1f}".replace("-", "−"), tint(active)),
            ]
        )
    p.table(
        ["模型", "环境", "普通·抵达", "自主·抵达", "普通·非零", "自主·非零", "有效组变化"],
        rows,
        [69, 157, 122, 122, 130, 130, 146],
        y=160,
        rh=34,
        highlight=(3, 5),
        numeric=range(2, 7),
        size=15,
    )
    p.text(
        43,
        402,
        874,
        28,
        "“抵达”要求亲自执行目标处的下一步。“非零”还要求该条优势非零。末列是全部题的有效组数差。",
        13.1,
        MUTED,
    )
    a = s.average_frequency("baseline", "with_signal")
    b = s.average_frequency("self", "with_signal")
    final_a = s.average_frequency("baseline", "with_signal", phase="final")
    final_b = s.average_frequency("self", "with_signal", phase="final")
    p.foot(
        f"每十万 token，目标处带非零优势的练习平均为普通组 {a:.1f} 次、自主组 {b:.1f} 次",
        f"六项等权。直接在目标处接手会增加抵达机会。末段统一从头练习时，普通组为 {final_a:.1f} 次、自主组为 {final_b:.1f} 次。",
    )
    p.note(
        "每条轨迹最多命中一次。只计已完成的四条一组，生成量分母含不完整残组。有效组指四条回报存在差异的组。按 32B 目标与按训练末段统计的对照见 results/exposure.csv。"
    )


def feedback(deck, s):
    p = Page(
        deck,
        "探索性分析   /   自主组的试做与训练",
        "哪些位置在训练时更常出现回报差？",
        9,
        s.slide_pages,
    )
    rows = s.probe_rows("self")
    total = sum(v["positions"] for v in rows)
    p.text(
        43,
        123,
        874,
        30,
        f"将每个选中位置和每个训练种子配对，共 {integer(total)} 个组合。按四次试做的表现分为三类。",
        15,
        MUTED,
    )
    for x, label in [
        (43, "试做时的表现"),
        (277, "第一组训练即有回报差"),
        (643, "至少一组有差"),
        (795, "曾提前至零步"),
    ]:
        p.text(x, 165, 220 if x < 640 else 123, 26, label, 13, MUTED, True, "left" if x < 640 else "right")
    p.line(42, 195, 918, 195, INK, 1.3)
    for j, r in enumerate(rows):
        y = 198 + 61 * j
        n = r["positions"]
        a = r["signal_first_visit_positions"] / n
        p.text(43, y + 3, 224, 29, r["label"], 16, INK, True)
        p.text(43, y + 32, 224, 22, f"{n} 个组合", 12.5, MUTED)
        p.rect(277, y + 20, 230, 15, LIGHT)
        if a:
            p.rect(277, y + 20, 230 * a, 15, BLUE)
        p.text(515, y + 10, 87, 34, pct(a), 17, BLUE, True, "right")
        for x, key in [(639, "signal_at_selected_positions"), (791, "advances_to_origin_positions")]:
            p.text(x, y + 10, 127, 34, pct(r[key] / n), 17, INK, True, "right")
        p.line(42, y + 58, 918, y + 58, FAINT)
    p.text(
        43,
        387,
        875,
        42,
        "前两列比例只看直接从选中位置接手的组。末列只计按连续全胜规则提前至原始起点的情况。",
        13.7,
        MUTED,
    )
    p.foot(
        "试做四次全胜的位置更常提前到原题，直接接手时较少出现回报差",
        "各类任务的难度、环境和访问次数不同。这里描述训练过程，删掉哪类起点能提高测试成绩仍需单独验证。",
    )
    p.note(
        "主表产生后补充的描述性拆分。首步指接手后的第一条新命令。第一类要求同组至少有一对轨迹的首步与回报均不同。"
        "按位置和种子组合计数，未重访也计入分母。同一个位置的三个种子共享试做记录。详细数据见 results/handoffs.csv。"
        + " ".join(
            f"{r['label']}，第一组有回报差 {r['signal_first_visit_positions']} / {r['positions']}。"
            for r in rows
        )
    )


def curriculum(deck, s):
    p = Page(
        deck,
        "课程与成本   /   训练生成量逐项相等",
        "有多少次真的把前面的步骤交还给了模型？",
        10,
        s.slide_pages,
    )
    p.text(
        43,
        124,
        873,
        30,
        "累计 54 次训练。提前和退回由单题的连续两组结果触发，最后阶段直接从头练习。",
        14.8,
        MUTED,
    )
    runs = []
    for arm, name in [("baseline", "普通 GRPO"), ("self", "自主选点"), ("reference", "32B 选点")]:
        runs.append(
            [
                name,
                integer(s.total("generated", arm)),
                integer(s.total("groups", arm)),
                pct(s.total("continued_groups", arm) / s.total("groups", arm)),
                integer(s.total("advance", arm)),
                integer(s.total("rollback", arm)),
                integer(s.total("replay_actions", arm)),
            ]
        )
    p.table(
        ["方案", "生成 token", "完整组数", "中途接手", "提前", "退回", "回放动作"],
        runs,
        [153, 145, 116, 117, 95, 89, 161],
        y=162,
        rh=40,
        highlight=(3,),
        numeric=range(1, 7),
        size=14.9,
    )
    p.text(43, 331, 871, 27, "同一生成量可以对应不同数量的完整组和有效更新", 16, INK, True)
    for j, (arm, label, shade) in enumerate(
        [("baseline", "普通", INK), ("self", "自主", BLUE), ("reference", "参考", SEA)]
    ):
        x0 = 43 + 295 * j
        p.text(x0, 365, 260, 26, label + " GRPO", 14, shade, True)
        p.text(
            x0,
            393,
            277,
            28,
            f"{integer(s.total('active_groups', arm))} 个有效组  /  {integer(s.total('updates', arm))} 次更新",
            13.4,
            INK,
        )
    p.foot(
        f"训练共生成 {integer(s.total('generated'))} 个 token，其中 {integer(s.total('dropped_tokens'))} 个属于预算末尾的残组",
        "标为中途接手的组至少回放一步。回放照常消耗环境步数。准备阶段的采样、试做和 32B 调用另外计算。",
    )
    p.note(
        f"全部训练使用 Qwen3 与 LoRA，秩 16，缩放 32，优化器 AdamW。末段共有 {integer(s.total('final_groups'))} 个完整组，均从原始起点开始。训练期间共发生 {integer(s.total('invalid_replay'))} 次起点恢复失败。"
    )


def alfworld(deck, s):
    p = Page(deck, "从头测试   /   ALFWorld", "拿到目标物品后，还有多少任务没做完？", 11, s.slide_pages)
    p.text(
        43,
        122,
        875,
        30,
        "每行合计 402 次测试。用模拟器的确认消息区分四类失败，成功以原生环境的最终判分为准。",
        14.5,
        MUTED,
    )
    rows = []
    for model in s.plan["models"]:
        for arm, name in [("baseline", "普通 GRPO"), ("self", "自主选点"), ("reference", "32B 选点")]:
            r = s.alf_rate(model, arm)
            rows.append(
                [
                    model.upper(),
                    name,
                    r["no_pickup"],
                    r["no_tool"],
                    r["after_tool"],
                    r["other_incomplete"],
                    r["success"],
                ]
            )
    p.table(
        ["模型", "方案", "未拿到目标", "拿到未处理", "处理后失败", "其余题拿到后失败", "成功"],
        rows,
        [76, 147, 122, 122, 123, 167, 119],
        y=159,
        rh=33,
        highlight=(2, 6),
        numeric=range(2, 7),
        size=15.3,
    )
    x = s.alf_rate("8b", "baseline", "tool")
    y = s.alf_rate("8b", "self", "tool")
    p.text(
        43,
        394,
        875,
        35,
        f"需要清洗、加热或冷却的 {x['n']} 次测试中，8B 普通组成功 {x['success']} 次，自主组成功 {y['success']} 次。",
        14.5,
        MUTED,
    )
    a = one(s.alf_pairs, model="8b", winner="baseline")
    b = one(s.alf_pairs, model="8b", winner="self")
    p.foot(
        f"8B 只有普通组成功的 {a['n']} 对中，自主组有 {a['no_pickup']} 次没拿到目标物品",
        f"只有自主组成功的 {b['n']} 对中，普通组有 {b['no_pickup']} 次没拿到目标。分步统计为事后描述，无法确定训练中的原因。",
    )
    p.note(
        "同一模型、同一道题和同一训练种子为一对。每行汇总 134 道题的三个种子。75 题需对目标物品做指定处理，"
        "其余 59 题包括放置、拿两件和灯下查看。拿错物品不计入拿到。两件任务以第一件为准。"
        "这四类失败与成功互斥。数据来自 results/alf_outcomes.csv 和 results/alf_discordant.csv。"
    )


def expanded(deck, s):
    p = Page(
        deck, "补充评测   /   ScienceWorld", "把测试扩展到全部 1,819 题，结论会变吗？", 12, s.slide_pages
    )
    rows = []
    for m in ("4b", "8b"):
        for pop, label in [("main", "主测试 · 240 题"), ("full", "完整集 · 1,819 题")]:
            rates = [s.rate(m, "sciworld", a, pop)["success"] for a in ("baseline", "self", "reference")]
            d = s.effect(m, "sciworld", pop=pop)
            rows.append(
                [
                    m.upper(),
                    label,
                    *[pct(v, 2) for v in rates],
                    (pp(d["delta"]), tint(d["delta"])),
                    bounds(d["ci"]),
                ]
            )
    p.table(
        ["模型", "范围", "普通 GRPO", "自主选点", "32B 选点", "自主 − 普通", "95% 区间"],
        rows,
        [61, 180, 119, 107, 105, 126, 178],
        y=125,
        rh=40,
        highlight=(3, 5),
        numeric=range(2, 7),
        size=14.2,
    )
    p.text(43, 334, 858, 27, "再让 30 类任务各占相同权重", 16, INK, True)
    d = []
    for m in ("4b", "8b"):
        a, b = [
            s.rate(m, "sciworld", arm, "full")["family_balanced_success"] for arm in ("self", "baseline")
        ]
        d.append(f"{m.upper()} 的自主组与普通组相差 {pp(a - b)} 个百分点")
    p.text(43, 371, 875, 31, "  ·  ".join(d), 14.7, MUTED)
    p.foot(
        "完整集包含原来的 240 题，新增 1,579 题，二者的成绩不能当成独立复现",
        "差值与 95% 区间均以百分点为单位。完整集按题等权，题量较大的任务类型对均值影响更大。",
    )
    p.note(
        "预先固定了补充测试清单和贪心解码设置。合并时每一道原题只计一次，未训练模型和三个方案都执行了额外评测。"
    )


def supplement(deck, s):
    p = Page(
        deck,
        "补充对照   /   相同的暂缓名单",
        "只推迟等分全败的题，效果会一样吗？",
        s.slide_pages - 3,
        s.slide_pages,
    )
    control = s.control
    sd = one(control["macro"], first="self", second="deferred")
    db = one(control["macro"], first="deferred", second="baseline")
    rows = []
    for m, e in s.cells:
        key = dict(model=m, env=e, population="main")
        a = one(control["contrasts"], **key, first="self", second="deferred")
        b = one(control["contrasts"], **key, first="deferred", second="baseline")
        rows.append(
            [
                m.upper(),
                ENV[e],
                pct(b["right"], 2),
                pct(a["right"], 2),
                pct(a["left"], 2),
                (pp(a["delta"]), tint(a["delta"])),
                bounds(a["ci"]),
            ]
        )
    p.table(
        ["模型", "环境", "普通", "只推迟", "自主组", "自主 − 只推迟", "95% 区间"],
        rows,
        [65, 170, 102, 107, 105, 143, 184],
        y=130,
        rh=35,
        highlight=(5,),
        numeric=range(2, 7),
        size=14.6,
    )
    p.text(
        43,
        380,
        874,
        28,
        f"清空所有前缀，沿用自主组的 {s.prep_total('deferred', 'self')} 个暂缓组合。只推迟相对普通的平均差为 {pp(db['delta'])} 个百分点。",
        14.2,
        MUTED,
    )
    p.text(
        43,
        409,
        874,
        25,
        f"探索性对照另用 {len(control['seeds'])} 个种子、{len(control['training'])} 次训练。中间起点与课程的作用仍然合在一起。",
        13.4,
        MUTED,
    )
    p.foot(
        f"相同的暂缓名单下，自主减只推迟的平均差为 {pp(sd['delta'])} 个百分点",
        f"按题配对的 95% 区间为 {bounds(sd['ci'])}。只推迟组仍需复用选点阶段的信息。",
    )
    p.note(
        "补充对照在主实验开始训练后、首个训练后模型评测前写定，未改动六项主比较。三组从相同初始化出发，生成量对齐。路径长短、访问顺序和有效组数量可能不同。"
    )


def stability(deck, s):
    p = Page(
        deck,
        "可靠性   /   模拟器与解码",
        "模型重新看到这些状态，选择会改变吗？",
        s.slide_pages - 1,
        s.slide_pages,
    )
    decoder = s.decoder
    if s.repeat:
        summary = s.repeat
        r = summary["totals"]
        rows = []
        for item in summary["partitions"]:
            name = ENV[item["env"]] + (" 补充集" if item["part"] == "extended" else " 主集")
            rows.append(
                [
                    name,
                    *[
                        integer(item[k])
                        for k in (
                            "episodes",
                            "identical",
                            "observation_first",
                            "actions_changed",
                            "success_changed",
                        )
                    ],
                ]
            )
        p.table(
            ["全新进程复测", "轨迹数", "整条一致", "观察先变", "动作有变", "成败有变"],
            rows,
            [232, 135, 133, 126, 126, 124],
            y=131,
            rh=37,
            numeric=range(1, 6),
            highlight=(5,),
            size=14.7,
        )
        spread = 100 * max(abs(e["change"]) for e in summary["effects"])
        macro = summary["main_macro"]
        description = (
            f"六项等权平均差由 {pp(macro['original_delta'])} 变为 {pp(macro['repeat_delta'])} 个百分点，单项最大变化 {spread:.2f} 个百分点"
            if macro
            else f"自主减普通的成功率差，复测时最多变化 {spread:.2f} 个百分点"
        )
        p.text(43, 323, 875, 32, description, 17, INK, True)
        p.text(
            43,
            360,
            874,
            28,
            "每一步都重新生成动作。初始状态、策略权重和解码设置不变。主表只用第一次评测。",
            14.2,
            MUTED,
        )
        p.text(
            43,
            396,
            875,
            29,
            f"复测 {integer(r['episodes'])} 次，其中从败转胜 {integer(r['gained'])} 次，从胜转败 {integer(r['lost'])} 次。两次测量共享同一批题。",
            14.2,
            MUTED,
        )
        note = (
            "逐条检查从头执行的两轮模型评测。动作改变和成败改变可能同时发生。复测不参与训练、选点或主表。"
        )
    else:
        rows = []
        for env in ENV:
            q = s.qa[env + "_solutions"]
            rows.append(
                [
                    ENV[env],
                    *[
                        integer(q[k])
                        for k in ("episodes", "from_probe", "actions", "changed", "lost_success")
                    ],
                ]
            )
        p.table(
            ["完整成功路线", "条数", "试做补证", "总步数", "存在差异", "失去成功"],
            rows,
            [220, 126, 130, 130, 140, 130],
            y=130,
            rh=41,
            numeric=range(1, 6),
        )
        p.text(43, 317, 875, 38, "前缀恢复之外，再次检查后续动作能否在原环境获得成功", 17.1, INK, True)
        p.text(43, 362, 875, 31, "没有原始成功记录的位置，以一次已成功的试做作为证据。", 15, MUTED)
        note = "全部路线来自训练题，只有已发生的前缀被用于训练。复查单独执行，不会将成功后缀交给训练策略。"
    p.foot(
        f"逐个位置对照 Transformers 前向，最高分 token 一致率为 {pct(decoder['top1_agreement'], 3)}",
        f"共比较 {integer(decoder['tokens'])} 个真实动作 token。BF16 计算次序可能影响选择，正式对照统一使用同一分页实现。",
    )
    p.note(
        note
        + " 解码核验固定输入历史，原版权重与第一组自主权重均参与，包含新生成命令的第一个 token 和后续 token。"
    )


def decision(deck, s):
    p = Page(
        deck, "结论   /   未见原题的完整成功率", "这些结果支持怎样的判断？", s.slide_pages, s.slide_pages
    )
    lo, hi = s.extremes()
    ref = s.average("reference", "baseline")
    direct = s.average("self", "reference")
    rows = [
        (
            "自主与普通",
            s.conclusion(),
            f"差值范围从 {s.effect_name(lo)} 的 {pp(lo['delta'])} 到 {s.effect_name(hi)} 的 {pp(hi['delta'])} 个百分点。",
            BLUE,
        ),
        (
            "更强的选点者",
            f"参考组相对普通组平均相差 {pp(ref['delta'])} 个百分点",
            f"自主减参考的平均差为 {pp(direct['delta'])} 个百分点，按题配对的 95% 区间为 {bounds(direct['ci'])}。",
            SEA,
        ),
        (
            "适用范围",
            "本轮回答的是固定训练生成量下的效果",
            "两个规模、三个种子共用各自的准备结果。推迟等分题、改变接手位置与课程推进共同发生。",
            INK,
        ),
    ]
    for j, (name, headline, sub, shade) in enumerate(rows):
        y = 133 + 100 * j
        p.line(43, y, 917, y, FAINT, 1)
        p.dot(52, y + 32, 9, shade)
        p.text(71, y + 11, 160, 40, name, 16, shade, True)
        p.text(235, y + 11, 678, 40, headline, 17.0, INK, True)
        p.text(235, y + 52, 681, 32, sub, 13.3, MUTED)
    p.foot(
        s.recommendation().rstrip("。"),
        "后续可在总成本对齐的条件下独立重采初始轨迹，检验只选试做回报有差异的位置能否提高完整成功率。",
    )
    p.note(
        "主比较使用每个任务上三个配对种子的平均差。所有六项等权，高阶模型只提供位置标签。次要比较和训练期指标用于解释结果，不用于改选训练种子或检查点。"
    )


def build(source, dest):
    s = Study(source)
    deck = new()
    start(deck, s)
    potato_case(deck, one(s.examples, env="alfworld"), 2, s.slide_pages)
    design(deck, 3, s.slide_pages)
    coverage(deck, s.data, 4, s.slide_pages)
    contrasting_examples(deck, s.examples, 5, s.slide_pages)
    preparation_cost(deck, s.data, 6, s.slide_pages)
    forest(deck, s)
    exposure(deck, s)
    feedback(deck, s)
    curriculum(deck, s)
    alfworld(deck, s)
    expanded(deck, s)
    if s.course:
        return_episode(deck, s.course, 13, s.slide_pages)
    if s.control:
        supplement(deck, s)
    replay_checks(deck, s.qa, s.slide_pages - 2, s.slide_pages)
    stability(deck, s)
    decision(deck, s)
    assert len(deck.slides) == s.slide_pages
    dest.parent.mkdir(parents=True, exist_ok=True)
    deck.save(dest)
    print("Saved", len(deck.slides), "editable pages at", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("docs/report/TGTE-slides.pptx"))
    args = parser.parse_args()
    build(args.results, args.out)
