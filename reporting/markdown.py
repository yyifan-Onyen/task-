"""Rebuild the repository's concise Chinese results document from audited tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from reporting.summary import ARM, ENV, Study, bounds, integer, one, pct, pp
from tgte.io import load


def grid(header, rows):
    def line(cells):
        assert len(cells) == len(header)
        return "| " + " | ".join(str(x).replace("|", r"\|") for x in cells) + " |"

    return "\n".join([line(header), line(["---", *(["---:"] * (len(header) - 1))]), *map(line, rows)])


def findings(s):
    d = s.principal
    return (
        f"**自主组的未见完整任务成功率为 {pct(d['left'], 2)}，普通 GRPO 为 {pct(d['right'], 2)}。** "
        f"两个模型规模和三个环境等权平均，相差 **{pp(d['delta'])} 个百分点**。"
        f"按题配对的 95% 区间为 {bounds(d['ci'])}，同时重抽训练种子和任务得到 {bounds(d['joint_ci'])}。"
        f"{s.uncertainty()}"
    )


def main_table(s):
    arms = ["base", "baseline", "self", "reference"]
    rows = []
    for m, e in s.cells:
        d = s.effect(m, e)
        rows.append(
            [
                f"{m.upper()} · {ENV[e]}",
                s.eval_size(e),
                *[pct(s.rate(m, e, a)["success"], 2) for a in arms],
                pp(d["delta"]),
                bounds(d["ci"]),
            ]
        )
    rows.append(
        [
            "六项等权",
            "—",
            *[pct(s.mean_rate(a), 2) for a in arms],
            pp(s.principal["delta"]),
            bounds(s.principal["ci"]),
        ]
    )
    return grid(["模型与环境", "题数", *[ARM[a] for a in arms], "自主 − 普通", "95% 区间"], rows)


def paired_table(s):
    groups = []
    for m, e in s.cells:
        d = s.effect(m, e)
        groups.append(
            [
                f"{m.upper()} · {ENV[e]}",
                *[f"{pair['wins']} / {pair['losses']}" for pair in d["paired"]],
                bounds(d["seed_range"]),
                bounds(d["joint_ci"]),
            ]
        )
    return grid(
        ["模型与环境", *s.plan["seeds"], "种子差值范围", "同时重抽的 95% 区间"],
        groups,
    )


def prep_table(s):
    rows = []
    for m, e in s.cells:
        first = s.start(m, e)
        own = s.pick(m, e)
        other = s.pick(m, e, "reference")
        rows.append(
            [
                f"{m.upper()} · {ENV[e]}",
                first["tasks"],
                first["all_fail"],
                first["mixed"],
                first["all_success"],
                own["selected"],
                own["immediate"],
                own["recovered"],
                other["selected"],
            ]
        )
    return grid(
        [
            "模型与环境",
            "训练题",
            "全败",
            "有成有败",
            "全胜",
            "自主采用",
            "首步分歧",
            "全败后成功",
            "参考采用",
        ],
        rows,
    )


def training_table(s):
    rows = []
    for a in s.plan["arms"]:
        numbers = [
            "generated",
            "groups",
            "continued_groups",
            "active_groups",
            "updates",
            "advance",
            "rollback",
            "replay_actions",
        ]
        rows.append([ARM[a], *[integer(s.total(k, a)) for k in numbers]])
    return grid(
        ["方案", "生成 token", "完整组", "中途组", "回报有差组", "更新", "提前", "退回", "回放动作"], rows
    )


def access(s):
    rows = []
    repeats = []
    for arm in ("self", "reference"):
        for r in s.access_rows(arm):
            rows.append(
                [
                    ARM[arm],
                    r["label"],
                    integer(r["positions"]),
                    integer(r["signal_at_selected_positions"]),
                    integer(r["immediate_at_selected_positions"]),
                ]
            )
        hit = one(s.visits, arm=arm, condition="first_contrast")
        repeats.append(
            f"{ARM[arm]} {hit['immediate_first_visit_positions']} / {hit['at_selected_positions']}"
        )
    return [
        "## 普通组是走不到，还是走到以后仍失败",
        "对每个选中的位置和每个种子，先查找普通组在允许回放阶段怎样从头做这道题。"
        "然后统计相应选点组直接从该处接手时，至少有一组出现回报差、至少有一组同时出现首步分歧的位置与种子组合数。",
        grid(["选点组", "普通组的情况", "组合数", "有回报差", "首步与回报均不同"], rows),
        "在试做已有首步分歧、训练时又直接从该位置接手的组合中，第一组新轨迹仍有首步与回报同时不同的比例为"
        + "，".join(repeats)
        + "。两次分歧的具体命令可以不同。"
        "这是基于训练访问的探索性诊断。普通组可能经由另一条路线做成同一道题，首步分歧也无法单独解释最终成败。",
    ]


def feedback(s):
    a = one(s.visits, arm="self", condition="all")
    b = one(s.visits, arm="reference", condition="all")

    def share(data):
        x, n = data["signal_at_selected_positions"], data["positions"]
        return f"{integer(x)} / {integer(n)}（{pct(x / n)}）"

    message = (
        f"把每个采用位置在每个种子下各计一次。允许回放时，原选中深度至少出现一组回报差的比例，"
        f"自主组为 {share(a)}，参考组为 {share(b)}。"
        f"按连续全胜规则提前至零步的组合数依次为 {a['advances_to_origin_positions']}、{b['advances_to_origin_positions']}。"
        "此处未将最后 20% 预算统一从头做题计作自行提前。[逐项访问记录](../../results/handoffs.csv)。"
    )
    if s.course:
        message += (
            "\n\n在 8B 参考组首次记录到的退回中，任务是把信用卡放到茶几上。"
            "回放 27 步到梳妆台，两组八次都先拿信用卡并成功。回放减至 13 步时，"
            "抽屉里只有手表，接下来的两组八次都先拿手表且失败，起点退回 27 步。"
            "四组均为组内等分，这道题触发了两次课程调整，期间没有直接提供非零优势。"
            "[查看这道训练题的所有访问](../../results/course_example.json)。"
        )
    return message


def probe_feedback(s):
    rows = []
    for arm in ("self", "reference"):
        for r in s.probe_rows(arm):
            n = r["positions"]
            values = [
                f"{r[k]}（{pct(r[k] / n)}）"
                for k in (
                    "signal_first_visit_positions",
                    "signal_at_selected_positions",
                    "advances_to_origin_positions",
                )
            ]
            rows.append([ARM[arm], r["label"], n, *values])
    return [
        "## 试做的表现能否提示哪里更容易练出回报差",
        "在主表产生后，我们按试做表现把已选位置拆成三类。每个位置和每个种子计作一个组合。"
        "首步指模型接手后的第一条新命令。第一类要求存在一对试做，首步和回报同时不同。",
        grid(
            ["方案", "试做表现", "组合数", "首组有回报差", "至少一组有回报差", "曾提前到原题"],
            rows,
        ),
        "前两列计数只看直接从选中位置接手的组，末列只统计按全胜规则提前至零步。"
        "四次试做都成功的位置，直接接手时较少出现回报差，但更常触发提前至零步。"
        "不同位置的难度、环境和重访次数都有差别。这个事后拆分不能证明去掉全胜位置能提高未见任务的成功率。",
    ]


def alf_outcomes(s):
    rows = []
    for m in s.plan["models"]:
        for arm in s.plan["arms"]:
            r = s.alf_rate(m, arm)
            rows.append(
                [
                    m.upper(),
                    ARM[arm],
                    r["no_pickup"],
                    r["no_tool"],
                    r["after_tool"],
                    r["other_incomplete"],
                    r["success"],
                ]
            )
    a = one(s.alf_pairs, model="8b", winner="baseline")
    b = one(s.alf_pairs, model="8b", winner="self")
    return [
        "## ALFWorld 从头测试时在哪里停下",
        "在主表产生后，逐条查找原生环境的确认消息，区分未拿到目标物品、拿到但未按要求处理、"
        "处理后仍失败和其余题拿到后失败。拿错类别不计入拿到。每行合并 134 题的三个种子，"
        "共 402 次交互，四类失败与成功互斥。",
        grid(["模型", "方案", "未拿到目标", "拿到未处理", "处理后失败", "其余题拿到后失败", "成功"], rows),
        f"需要清洗、加热或冷却的 75 题共 225 次交互，8B 普通组成功 {s.alf_rate('8b', 'baseline', 'tool')['success']} 次，"
        f"自主组成功 {s.alf_rate('8b', 'self', 'tool')['success']} 次。其余 59 题分别成功 "
        f"{s.alf_rate('8b', 'baseline', 'other')['success']} 和 {s.alf_rate('8b', 'self', 'other')['success']} 次。",
        f"逐题、逐种子配对，8B 只有普通组成功的 {a['n']} 对中，自主组有 {a['no_pickup']} 次未拿到目标。"
        f"只有自主组成功的 {b['n']} 对中，普通组有 {b['no_pickup']} 次未拿到目标。"
        "这是对[已记录结果](../../results/alf_outcomes.csv)的事后描述，无法据此把差距归因给特定训练事件。"
        "另见[仅一方成功的配对](../../results/alf_discordant.csv)。",
    ]


def extended_table(s):
    rows = []
    for m in s.plan["models"]:
        d = s.effect(m, "sciworld", pop="full")
        rows.append(
            [
                m.upper(),
                *[pct(s.rate(m, "sciworld", a, "full")["success"], 2) for a in ("base", *s.plan["arms"])],
                pp(d["delta"]),
                bounds(d["ci"]),
            ]
        )
    return grid(["Qwen3", "原版", "普通", "自主", "参考", "自主 − 普通", "95% 区间"], rows)


def practice_table(s):
    def pair(m, e, a):
        return " / ".join(f"{s.frequency(m, e, a, key):.1f}" for key in ["encounters", "with_signal"])

    return grid(
        ["模型与环境", "普通组", "自主组", "参考组", "自主 − 普通成功率"],
        [
            [
                f"{m.upper()} · {ENV[e]}",
                *[pair(m, e, a) for a in s.plan["arms"]],
                pp(s.effect(m, e)["delta"]),
            ]
            for m, e in s.cells
        ],
    )


def control_pages(s, directory):
    d = directory / "deferral"
    if not (d / "summary.json").exists():
        return []
    control = load(d / "summary.json")
    assert load(d / "audit.json")["full"]
    sd = one(control["macro"], first="self", second="deferred")
    db = one(control["macro"], first="deferred", second="baseline")
    rows = []
    for m, e in s.cells:
        keys = dict(model=m, env=e, population="main")
        a = one(control["contrasts"], **keys, first="self", second="deferred")
        b = one(control["contrasts"], **keys, first="deferred", second="baseline")
        rows.append(
            [f"{m.upper()} · {ENV[e]}", pct(a["right"], 2), pp(a["delta"]), bounds(a["ci"]), pp(b["delta"])]
        )
    rows.append(["六项等权", pct(sd["right"], 2), pp(sd["delta"]), bounds(sd["ci"]), pp(db["delta"])])
    n = len(control["training"])
    cost = sum(r["generated"] for r in control["training"])
    return [
        "## 只推迟题目能否解释结果",
        f"另做 {n} 次探索性训练，沿用自主组暂缓的 {integer(s.prep_total('deferred', 'self'))} 个模型与题目组合，"
        f"清空所有回放前缀，从头完成每一组。共用 {len(control['seeds'])} 个配对种子，额外生成 {integer(cost)} 个 token。"
        "该对照在主实验开始后、首个训练后模型评测前写定，分开报告。",
        grid(["模型与环境", "只推迟成功率", "自主 − 只推迟", "95% 区间", "只推迟 − 普通"], rows),
        f"用相同的暂缓名单时，加入中间起点与课程后，平均差为 {pp(sd['delta'])} 个百分点。"
        f"只推迟相对普通的差值为 {pp(db['delta'])}，区间为 {bounds(db['ci'])}。"
        "路径长度、访问顺序、分组回报和更新次数仍可能改变，无法据此拆出每条规则的单独作用。"
        "详见[补充逐项数据](../../results/deferral/contrasts.csv)。",
    ]


def quality(s, directory):
    check = load(directory / "decoder_check.json")
    qa = s.qa
    opened = s.reissues["summary"]
    science = opened["sciworld"]
    solutions = [qa[k + "_solutions"] for k in ENV]
    stability = directory / "stability/summary.json"
    lines = [
        "## 复核与边界",
        f"- **回放。** 重新执行 {integer(sum(v['episodes'] for v in solutions))} 个采用起点对应的完整成功路线，共 "
        f"{integer(sum(v['actions'] for v in solutions))} 步。接手前出现差异 {sum(v['prefix_changed'] for v in solutions)} 次，"
        f"整条路线出现差异 {sum(v['changed'] for v in solutions)} 次，成功转为失败 {sum(v['lost_success'] for v in solutions)} 次。"
        "ALFWorld 前期曾有不同容器共用缓存的问题，修复后两个规模都重新采样，旧记录全部排除。",
        f"- **模拟器。** 固定测试动作再执行 {integer(sum(a['episodes'] for a in opened.values()))} 条原始评测轨迹。"
        f"ScienceWorld 的 {integer(science['episodes'])} 条中有 {integer(science['differences'])} 条出现差异，"
        f"{integer(science['reward_changed'])} 条最终得分变化，{integer(science['success_changed'])} 条成败变化。"
        f"其中有 {integer(science['numbered_menu'])} 条首次差异发生在含编号菜单的观察，"
        f"这类轨迹有 {integer(science['numeric_reply'])} 条随后使用了数字命令。"
        "保留第一次评测。训练中回放无法核对时丢弃对应起点。",
        grid(
            ["原始题集", "固定命令回放", "出现差异", "最终分数变化", "成败变化"],
            [
                [
                    ("主测试" if part == "test" else "补充集") + " · " + ENV[env],
                    *[
                        integer(s.replay_total(k, part=part, env=env))
                        for k in ("episodes", "differences", "reward_changed", "success_changed")
                    ],
                ]
                for part in ("test", "extended")
                for env in ENV
                if part == "test" or env == "sciworld"
            ],
        ),
        f"- **解码。** 对 {integer(check['rows'])} 次训练集交互逐 token 固定历史，将分页解码与 Transformers 整段计算对照。"
        f"共 {integer(check['tokens'])} 个位置，最高分 token 不同的有 {integer(check['top1_different'])} 个，"
        f"一致率为 {pct(check['top1_agreement'], 3)}，平均 KL 为 {check['mean_kl_nats']:.6g} nat。"
        "两条 BF16 计算路径不保证逐位一致，两种规模的所有正式对照均使用同一分页实现。",
    ]
    if stability.exists():
        r = load(stability)
        t = r["totals"]
        changes = [abs(x["change"]) for x in r["effects"]]
        lines.append(
            f"- **重新决策。** 另启模型和模拟器进程做了 {integer(t['episodes'])} 次配对复测，"
            f"{integer(t['actions_changed'])} 次动作序列不同，{integer(t['success_changed'])} 次成败不同。"
            f"有 {integer(t['numbered_menu'])} 条轨迹最先在编号菜单出现差异，"
            f"其中 {integer(t['action_changes_after_menu'])} 条的后续动作序列改变。"
            f"复测范围内，自主减普通的差值变动绝对值最大为 {100 * max(changes):.2f} 个百分点。"
            "两轮不合并。[复测分项](../../results/stability/effects.csv)。"
        )
        if r["main_macro"]:
            macro = r["main_macro"]
            lines.append(
                f"单独重算六项主比较，复测时普通组成功率为 {pct(macro['repeat_baseline'], 2)}，"
                f"自主组为 {pct(macro['repeat_self'], 2)}。自主减普通的差值从 "
                f"{pp(macro['original_delta'])} 变为 {pp(macro['repeat_delta'])} 个百分点。"
                "两轮共享权重、题目及训练种子，复测不能用来增加样本量。"
            )
    lines += [
        "- **外推。** 三个种子共享各自规模和环境的初始轨迹与选点。区间衡量已训练策略在既定题型上的不确定性，"
        "没有覆盖重新采集整套起始轨迹、全新房屋或新模型架构的变化。各项区间未经多重比较校正。",
        "## 复现入口",
        "在项目根目录执行 `python -m scripts.reproduce` 可在 CPU 上从逐条数据复算平均值和配对区间，需要 NumPy 和 SciPy。"
        "训练、环境、适配器使用及其他校验见[项目说明](../../README.md)。列定义与分母见[数据字典](../../results/README.md)。"
        "实验设计见[主协议](../protocol.md)和[补充检查](../mechanism.md)。",
    ]
    return lines


def render(directory):
    s = Study(directory)
    total_eval = sum(r["episodes"] for r in s.audit["evaluation"])
    first_failed = s.prep_total("all_fail")
    ours = s.prep_total("recovered", "self")
    ref = s.average("reference", "baseline")
    direct = s.average("self", "reference")
    lines = [
        "# 从成败轨迹选择起点，能否提高未见任务的完整成功率？",
        "Qwen3-4B 与 Qwen3-8B · ALFWorld、ScienceWorld、WebShop · 2026 年 12 月 29 日",
        findings(s),
        s.recommendation(),
        main_table(s),
        f"{s.conclusion()}。原版是未经本轮训练的模型，另外三列各取三个配对种子的平均。"
        f"普通组相对原版相差 {pp(s.avg_change('baseline', 'base'))} 个百分点，自主组相差 {pp(s.avg_change('self', 'base'))} 个百分点。"
        "所有差值都由未舍入成功率计算，单位为百分点。六项等权，不随各环境题量加权。",
        "## 一次分叉与它的限制",
        "在 4B 的一道 ALFWorld 训练题里，模型需要把加热后的土豆放到餐桌。四次从头尝试只有一次成功。"
        "程序重放走到冰箱、开门、拿出土豆这三步，剩下 27 次操作。模型仍要决定去哪里。四次试做中，三次走向微波炉并完成任务，一次走向炉灶后失败。"
        "这是安排练习的位置线索，单次成败不能证明选择炉灶必然导致失败。",
        "ScienceWorld 的一道煮沸任务最初四次都失败。接手后有两次都先看碗，最后分别得到 0.02 和 1.00。"
        "相同的第一步也可能走向不同结果。三个环境的原始样例见[训练案例](../../results/examples.json)。",
        "## 起点从哪里来",
        prep_table(s),
        f"共 {integer(s.prep_total('tasks'))} 个模型与训练题组合，各从头做四次。"
        f"在 {integer(first_failed)} 个全败组合中，自主组仅有 {ours} 个（{pct(ours / first_failed, 2)}）在试做中成功并采用了中途起点。"
        "首步分歧指试做中存在第一步动作不同且最后得分也不同的轨迹对，可能与全败后成功重叠。"
        "来自成功轨迹的位置要完整回放验证，来自失败轨迹的位置必须有新的成功续做。步数从原上限中扣除。",
        "## 训练机会有没有增加",
        "以自主组事先选定的接手位置为共同参照。每格是每十万训练 token 的“到达并做出新选择次数 / 其中轨迹优势非零次数”。"
        "要求同一题、相同的前缀动作与可见观察。直接从这里接手会自然增加次数，未见题从头成功率另列在末列。",
        practice_table(s),
        f"普通组平均有 {s.average_frequency('baseline', 'with_signal'):.1f} 次带非零优势的练习，自主组为 "
        f"{s.average_frequency('self', 'with_signal'):.1f} 次。若改以参考组选的位置为参照，普通组与自主组分别为 "
        f"{s.average_frequency('baseline', 'with_signal', target='reference'):.1f} 和 "
        f"{s.average_frequency('self', 'with_signal', target='reference'):.1f} 次。"
        f"最后阶段两组都从头做原题时，以自主组位置为参照，普通组为 "
        f"{s.average_frequency('baseline', 'with_signal', phase='final'):.1f} 次，自主组为 "
        f"{s.average_frequency('self', 'with_signal', phase='final'):.1f} 次。"
        "末段各组的任务顺序和策略仍不同，频次变化无法单独证明哪项能力发生了改变。",
        f"8B 的 ALFWorld 能说明两项指标为何需要分开看。预选位置的非零优势练习从每十万 token "
        f"{s.frequency('8b', 'alfworld', 'baseline', 'with_signal'):.1f} 次变为 "
        f"{s.frequency('8b', 'alfworld', 'self', 'with_signal'):.1f} 次，"
        f"测试成功率从 {pct(s.rate('8b', 'alfworld', 'baseline')['success'], 2)} 变为 "
        f"{pct(s.rate('8b', 'alfworld', 'self')['success'], 2)}。",
        *access(s),
        *probe_feedback(s),
        "## 训练预算与额外成本",
        training_table(s),
        f"对全部训练题计数，自主组比普通组多 {integer(s.total('groups', 'self') - s.total('groups', 'baseline'))} 个完整组，"
        f"其中有回报差的组数净增 {integer(s.total('active_groups', 'self') - s.total('active_groups', 'baseline'))}。"
        f"优势非零的动作 token 从 {integer(s.total('signal_tokens', 'baseline'))} 增至 {integer(s.total('signal_tokens', 'self'))}，"
        f"增幅为 {pct(s.total('signal_tokens', 'self') / s.total('signal_tokens', 'baseline') - 1, 2)}。"
        "这些汇总按实际条数累加，与按六项等权统计的指定位置频次口径不同。",
        feedback(s),
        "使用四张 A100 40 GB 并行运行独立实验。TRL 1.4.0 的 GRPOTrainer 处理组内优势和策略损失，"
        "BF16 基座只更新注意力投影的秩 16 LoRA。每组同题同起点同历史，仅接手后新生成的动作 token 参与损失。"
        "连续两组全胜后将回放步数向下取半，提前后连续两组全败且各组内等分则退回。达到 80% 预算后的新采样批一律从头做题。",
        f"主实验 54 次训练实际生成 {integer(s.total('generated'))} 个 token。"
        f"一轮准备另用 {integer(s.prep_total('initial_tokens'))} 个初始采样 token，自主和参考试做分别用 "
        f"{integer(s.prep_total('probe_tokens', 'self'))} 与 {integer(s.prep_total('probe_tokens', 'reference'))} 个。"
        f"两组各提名 {integer(s.prep_total('slots', 'self'))} 个候选，实际续做 "
        f"{integer(s.prep_total('probes', 'self'))} 与 {integer(s.prep_total('probes', 'reference'))} 条。"
        "验证淘汰数不同。对齐的是训练时策略生成量，选点需额外开销。",
        f"Qwen3-32B-AWQ 只向参考组提供位置标签，共 {integer(s.prep_total('selector_calls'))} 次提名调用，"
        f"输入 {integer(s.prep_total('selector_input_tokens'))} 个 token，输出 {integer(s.prep_total('selector_output_tokens'))} 个。"
        f"参考组相对普通组平均差为 {pp(ref['delta'])}，区间为 {bounds(ref['ci'])}。自主组相对参考组为 "
        f"{pp(direct['delta'])}，区间为 {bounds(direct['ci'])}。自主组的两个模型各用自己的轨迹和环境得分。",
        "## 同题配对的胜负",
        "每格依次列出仅自主组成功、仅普通组成功的题数。两个模型在相同分区上评测，每个末次权重每道题从零步贪心执行一次。"
        "先在同一道题上平均三个训练种子的差异，再按题平均。主区间在房间、任务类型或商品类别内配对抽题 20,000 次。",
        paired_table(s),
        *alf_outcomes(s),
        "## ScienceWorld 的全部 1,819 个测试变体",
        extended_table(s),
        f"主实验连同原版及补充测试，共 {integer(total_eval)} 次从头评测。此表合并原有 240 题与其余 1,579 题，每题计一次，"
        "按测试变体自然占比汇总。与主表共享样本。按 30 个类型等权时，自主减普通的结果分别为 "
        + "、".join(
            f"{m.upper()} {pp(s.rate(m, 'sciworld', 'self', 'full')['family_balanced_success'] - s.rate(m, 'sciworld', 'baseline', 'full')['family_balanced_success'])}"
            for m in s.plan["models"]
        )
        + " 个百分点。",
        *control_pages(s, directory),
        *quality(s, directory),
    ]
    return "\n\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("docs/report/TGTE-report.md"))
    args = p.parse_args()
    text = render(args.results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print("Saved", args.out, len(text), "characters")
