"""Static cost curves and paired contrasts at actual target interaction counts."""

import argparse
import json
import math
from html import escape
from pathlib import Path

R = Path("results/tte")
INK, SUB, GRID = "#162C40", "#475F74", "#D7E0E7"
STYLES = {
    "tte": ("TTE", "#006B70", "circle", ""),
    "target": ("仅目标训练", "#434D9B", "square", "9 5"),
    "probe_random": ("随机排序再试做", "#677584", "triangle", "3 5"),
    "probe_shared": ("共享排序再试做", "#AB4618", "diamond", ""),
}


class SVG:
    def __init__(self, title, description, width=1060, height=478):
        self.body = [
            '<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            'role="img" aria-labelledby="title description" '
            'font-family="DejaVu Sans, Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
            f'<title id="title">{escape(title)}</title><desc id="description">{escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
        ]

    def rect(self, x, y, w, h, fill):
        self.body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

    def label(self, x, y, text, size=18, fill=INK, anchor="start", bold=False):
        weight = 700 if bold else 400
        self.body.append(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{fill}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{escape(str(text))}</text>'
        )

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.body.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{width}"{d}/>'
        )

    def marker(self, x, y, method, r=5):
        _, color, symbol, _ = STYLES[method]
        style = f'fill="{color}" stroke="white" stroke-width="1.3"'
        if symbol == "circle":
            tag = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" {style}/>'
        else:
            coords = {
                "triangle": [(0, -1.2), (1.2, 1), (-1.2, 1)],
                "square": [(-0.9, -0.9), (-0.9, 0.9), (0.9, 0.9), (0.9, -0.9)],
                "diamond": [(0, -1.25), (1.25, 0), (0, 1.25), (-1.25, 0)],
            }[symbol]
            xy = " ".join(f"{x + u * r:.2f},{y + v * r:.2f}" for u, v in coords)
            tag = f'<polygon points="{xy}" {style}/>'
        self.body.append(tag)

    def finish(self):
        return "\n".join([*self.body, "</svg>", ""])


def limits(values, step):
    return math.floor((min(values) - 0.002) / step), math.ceil((max(values) + 0.002) / step)


def chart(name, split, budgets):
    stages = sorted(budgets, key=int)
    entries = [budgets[k]["macro"] for k in stages]
    costs = [item["tte"]["cost_per_fold"]["target"] for item in entries]
    assert len(costs) == 5 and costs == sorted(set(costs))
    assert all(
        item[m]["cost_per_fold"]["target"] == c
        for item, c in zip(entries, costs, strict=True)
        for m in STYLES
    )
    title = f"{name}   /   {split}   ·   六模型平均"
    desc = "各点为按原题汇总的独立复测偏差。右图展示同一批原题上的配对差和 95% 区间。"
    for m, (label, *_) in STYLES.items():
        desc += (
            label
            + "，"
            + "，".join(
                f"{c} 次 {d[m]['deviation']['point']:.4f}" for c, d in zip(costs, entries, strict=True)
            )
            + "。"
        )
    g = SVG(title, desc)
    g.label(18, 30, title, 21, bold=True)
    for x, (m, (label, color, _, dash)) in zip([427, 522, 689, 881], STYLES.items(), strict=True):
        g.line(x, 24, x + 33, 24, color, 3, dash)
        g.marker(x + 16.5, 24, m, 5.6)
        g.label(x + 42, 30, label, 17)
    g.line(16, 54, 1045, 54)
    g.label(18, 89, "A    平均难度偏差", 21, bold=True)
    g.label(520, 89, "越低越好", 17, SUB, "end")
    g.label(570, 89, "B    TTE 减对照", 21, bold=True)
    g.label(1044, 89, "配对 95% 区间", 17, SUB, "end")
    top, bottom = 121, 386
    xlo, xhi = 75, 506
    lo, hi = limits([v[m]["deviation"]["point"] for v in entries for m in STYLES], 0.02)

    def x(c):
        return xlo + (c - costs[0]) / (costs[-1] - costs[0]) * (xhi - xlo)

    def y(v):
        return bottom - (v / 0.02 - lo) / (hi - lo) * (bottom - top)

    for i in range(lo, hi + 1):
        yy = y(i * 0.02)
        g.line(xlo, yy, xhi, yy)
        g.label(xlo - 13, yy + 6, f"{i * 0.02:.2f}", 17, SUB, "end")
    for k, c in zip(stages, costs, strict=True):
        g.line(x(c), top, x(c), bottom, "#ABBAC4" if k == "32" else "#E6EBF0", 1.5, "4 4")
        g.label(x(c), 417, c, 17, INK, "middle", k == "32")
    for m, (_, color, _, dash) in STYLES.items():
        points = [(x(c), y(v[m]["deviation"]["point"])) for c, v in zip(costs, entries, strict=True)]
        for a, b in zip(points, points[1:]):
            g.line(*a, *b, color, 3.8 if not dash else 2.8, dash)
        for i, (cx, cy) in enumerate(points):
            # Two identical choices at k=0. Draw a smaller diamond over the TTE circle.
            g.marker(cx, cy, m, (8 if m == "tte" else 4) if not i and m in {"tte", "probe_shared"} else 6)
    g.label((xlo + xhi) / 2, 459, "每折目标模型作答次数", 18, INK, "middle")
    g.line(547, 73, 547, 460)
    contrasts = ["target", "probe_shared"]
    vals = [z for d in entries for m in contrasts for z in d[m]["tte_minus"]["deviation"]["ci95"]]
    for step in (0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.20):
        start, stop = limits([0, *vals], step)
        if stop - start <= 5:
            break

    def dx(v):
        return 648 + (v / step - start) / (stop - start) * 372

    def ry(i):
        return top + (i + 0.5) * (bottom - top) / len(entries)

    g.rect(569, ry(stages.index("32")) - 25, 475, 50, "#EFF4F6")
    for t in range(start, stop + 1):
        xx = dx(t * step)
        g.line(xx, top, xx, bottom, GRID if t else "#788B99", 1 if t else 1.8)
        text = f"{t * step:+.2f}".replace("-", "−") if t else "0"
        g.label(xx, 417, text, 17, SUB, "middle")
    for i, (c, d) in enumerate(zip(costs, entries, strict=True)):
        g.label(630, ry(i) + 6, c, 17, INK, "end", stages[i] == "32")
        for m, offset in zip(contrasts, (-9, 9), strict=True):
            z = d[m]["tte_minus"]["deviation"]
            a, b = map(dx, z["ci95"])
            yy = ry(i) + offset
            g.line(a, yy, b, yy, STYLES[m][1], 3)
            for xx in (a, b):
                g.line(xx, yy - 5, xx, yy + 5, STYLES[m][1], 1.7)
            g.marker(dx(z["point"]), yy, m, 6)
    g.label(648, 459, "负值有利于 TTE", 17, SUB)
    g.label(1020, 459, "正值有利于对照", 17, SUB, "end")
    return g.finish()


def render(env):
    source = json.loads((R / f"{env}-results.json").read_text())
    for s, split in (("agent", "逐个留出"), ("family", "整族留出")):
        title = {"web": "WebShop", "alf": "ALFWorld"}[env]
        (R / f"{env}-{s}.svg").write_text(chart(title, split, source[s]["budgets"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    render(p.parse_args().env)
