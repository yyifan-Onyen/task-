"""One local, printable Chinese report. All outcome pages require verified data."""

from __future__ import annotations

import argparse
from math import ceil
from pathlib import Path
from statistics import mean

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from reporting.printfile import embed_fonts, print_pdf
from reporting.summary import ARM, ENV, SHORT, Study, bounds, integer, magnitude, one, pct, pp
from tgte.io import load
from tgte.splits import tasks
from tgte.study import protocol

ROOT = Path(__file__).parent / "paper"
SECTIONS = [
    ("main", "主要结果", "测试成功率以题为单位。差值以百分点表示。"),
    ("intervals", "配对比较", "同一题的三次测试共享任务信息，按题配对重抽。"),
    ("method", "实验方法", "协议文件见 configs/study.json 与 docs/protocol.md。"),
    ("examples", "接手位置", "三个案例均来自 4B 的训练题。原始动作见 results/examples.json。"),
    ("selection", "选点与准备成本", "候选名额逐题匹配。试做成本按实际完成量计算。"),
    ("practice", "练习机会", "完整定义见 docs/mechanism.md。计数来自训练轨迹。"),
    ("access", "抵达与选择", "只计允许回放阶段的完整组。四条新轨迹的命令按实际提交给模拟器的文本比较。"),
    ("curriculum", "课程与训练信号", "按实际策略生成量计费。最后不足四条的组不更新。"),
    (
        "handoffs",
        "起点的后续",
        "访问明细见 results/handoff_visits.csv.gz。事件计数与涉及的位置数分开统计。",
    ),
    (
        "objects",
        "拿取与处理",
        "仅使用 ALFWorld 第一次测试的确认消息。逐题证据见 results/alf_events.csv.gz。",
    ),
    ("secondary", "参考组与补充评测", "完整 ScienceWorld 测试集已含主测试的 240 题。"),
    ("control", "补充对照", "只推迟题目的对照单独训练，不计入主实验预算。"),
    ("seeds", "分种子明细", "20261228、20261229、20261230 是随机种子编号。"),
    ("stability", "运行稳定性", "固定日志动作、让模型重新决策与逐 token 对照分别计数。"),
    ("audit", "复核与边界", "代码、清单、逐条记录及复算命令见项目说明。"),
]


class Preparation(Study):
    def __init__(self, root):
        self.plan = protocol()
        self.cells = [(m, e) for m in self.plan["models"] for e in self.plan["envs"]]
        self.data = load(root / "preparation.json")
        self.examples = load(root / "examples.json")
        self.qa = load(root / "simulator_checks.json")


def paper(source, dest, preparation=False, check=True):
    env = Environment(
        loader=FileSystemLoader(ROOT),
        undefined=StrictUndefined,
        autoescape=select_autoescape(["html"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.globals.update(
        integer=integer,
        pp=pp,
        pct=pct,
        bounds=bounds,
        one=one,
        mean=mean,
        abs=abs,
        ceil=ceil,
        magnitude=magnitude,
        enumerate=enumerate,
        zip=zip,
        ENV=ENV,
        ARM=ARM,
        SHORT=SHORT,
        range=range,
        fmt=lambda v, d=1: f"{v:,.{d}f}",
        tone=lambda v: "positive" if v > 0.00005 else ("negative" if v < -0.00005 else "neutral"),
    )
    s = Preparation(source) if preparation else Study(source)
    totals = {k: len(tasks(k, "test")) for k in s.plan["envs"]}
    surface = {"s": s, "n": totals, "date": "2026.12.29", "plan": s.plan, "prep": preparation}
    sections = SECTIONS[:]
    if preparation:
        sections = [v for v in sections if v[0] in ("method", "examples", "selection")]
    else:
        surface["control"] = s.control
        if not s.control:
            sections = [v for v in sections if v[0] != "control"]
        effects = [*s.principal_cells, s.principal]
        surface["span"] = max(
            4, 2 * ceil(50 * max(abs(v) for r in effects for key in ["ci", "joint_ci"] for v in r[key]))
        )
        surface["joint"] = s.principal["joint_ci"]
        surface["episodes"] = sum(r["episodes"] for r in s.audit["evaluation"])
        surface["clustered"] = load(source / "clustered.json")
        for row in surface["clustered"]["cells"]:
            if row["population"] == "main":
                surface["span"] = max(surface["span"], 2 * ceil(50 * max(map(abs, row["ci"]))))
        surface["resources"] = load(source / "resources.json")
        surface["highseeds"] = sum(r["positive_seeds"] == 3 for r in s.principal_cells)
        surface["lowseeds"] = sum(r["seed_range"][1] < 0 for r in s.principal_cells)
        surface["ci_contains_zero"] = sum(r["ci"][0] <= 0 <= r["ci"][1] for r in s.principal_cells)
        surface["avg_more_signals"] = sum(s.signal_change(m, e) > 0 for m, e in s.cells)
        surface["extra_qa"] = (
            load(source / "evaluation_replays.json")
            if (source / "evaluation_replays.json").exists()
            else None
        )
        surface["families"] = load(source / "families.json") if (source / "families.json").exists() else []
    surface["sections"] = sections
    raw = env.get_template("index.html").render(**surface)
    html = embed_fonts(raw)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html, encoding="utf-8")
    print_pdf(dest, dest.with_suffix(".pdf"), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path)
    p.add_argument("--preparation", action="store_true")
    p.add_argument(
        "--inspect", action="store_true", help="Render a layout preview even if an overflow is detected"
    )
    opts = p.parse_args()
    base = "runs/checks/prep-paper.html" if opts.preparation else "docs/report/TGTE-report.html"
    paper(opts.results, opts.out or Path(base), opts.preparation, not opts.inspect)
