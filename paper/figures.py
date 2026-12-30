"""Generate two vector plots from measured results using the standard library."""

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT = HERE.parent / "results/lgte"
INK, GRAY, LINE, TEAL, ORANGE = "#17364b", "#536b79", "#d4e0e1", "#11786c", "#b64b23"
MODELS = ("4b-lora", "8b-lora")


class Plot:
    def __init__(self, height):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" viewBox="0 0 760 {height}">',
            '<g font-family="DejaVu Sans, Noto Sans CJK SC, sans-serif">',
        ]

    def label(self, x, y, s, anchor="middle", size=15, color=INK, bold=False):
        weight = "bold" if bold else "normal"
        self.items.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}" fill="{color}">{s}</text>'
        )

    def line(self, x, y, u, v, c=LINE, width=1, dash="none"):
        self.items.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def box(self, x, y, w, h, c):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def save(self, name):
        (HERE / name).write_text("\n".join([*self.items, "</g></svg>"]))


def gains():
    data = json.loads((RESULT / "gate.json").read_text())
    rows = [data[k] for k in (*MODELS, "mean")]
    span = max(0.06, max(abs(c) for r in rows for c in r["ci95"]))
    unit = 0.025 if span <= 0.09 else 0.05
    low = min(-1, math.floor(min(r["ci95"][0] for r in rows) / unit))
    high = max(round(0.05 / unit) + 1, math.ceil(max(r["ci95"][1] for r in rows) / unit))

    def x(v):
        return 112 + 408 * ((v / unit - low) / (high - low))

    g = Plot(226)
    g.label(0, 20, "模型", anchor="start", bold=True)
    g.label(650, 20, "ΔR² 与 95% 区间", bold=True)
    g.box(0, 144, 758, 46, "#edf5f4")
    for j in range(low, high + 1):
        a = x(j * unit)
        g.line(a, 32, a, 191, GRAY if j == 0 else LINE, 1.5 if j == 0 else 1)
        g.label(a, 215, f"{j * unit:.3f}" if unit < 0.05 else f"{j * unit:.2f}", size=13, color=GRAY)
    g.line(x(0.05), 31, x(0.05), 191, ORANGE, 2, "5 4")
    g.label(x(0.05), 20, "门槛 0.05", color=ORANGE, size=14, bold=True)
    for i, (name, r) in enumerate(zip(("4B", "8B", "平均"), rows, strict=True)):
        y = 55 + i * 56
        left, right = r["ci95"]
        color = TEAL if i == 2 else INK
        g.label(3, y + 5, name, anchor="start", bold=True, color=color)
        g.line(x(left), y, x(right), y, color, 3)
        for side in [left, right]:
            g.line(x(side), y - 6, x(side), y + 6, color, 2)
        g.items.append(
            f'<circle cx="{x(r["gain"])}" cy="{y}" r="6.2" fill="{color}" stroke="white" stroke-width="1.5"/>'
        )
        g.label(
            753,
            y + 5,
            f"{r['gain']:+.3f}  [{left:+.3f}, {right:+.3f}]",
            anchor="end",
            color=color,
            size=15,
            bold=i == 2,
        )
    g.save("gain.svg")


def histograms():
    data = json.loads((RESULT / "pilot-summary.json").read_text())
    g = Plot(284)
    counts = [data[k]["pilot"]["hist"] for k in MODELS]
    ymax = math.ceil(max(max(v) for v in counts) / 100) * 100
    g.label(4, 17, "改法数", anchor="start", color=GRAY)
    for i, c in enumerate([TEAL, INK]):
        g.box(511 + i * 117, 5, 16, 13, c)
        g.label(
            534 + i * 117, 17, ["4B + LoRA", "8B + LoRA"][i], anchor="start", color=c, bold=True, size=14
        )
    for v in range(0, ymax + 1, 100):
        y = 232 - 187 * v / ymax
        g.line(45, y, 755, y)
        g.label(35, y + 4, v, anchor="end", color=GRAY, size=13)
    for i in range(9):
        x = 82 + i * 79
        for j, c in enumerate([TEAL, INK]):
            n = counts[j][i]
            h = 187 * n / ymax
            g.box(x - 30 + 31 * j, 232 - h, 28, h, c)
            g.label(x - 16 + 31 * j, 225 - h, n, color=c, bold=True, size=13)
        g.label(x, 254, i, color=INK, bold=True)
    g.label(391, 280, "每个改法在 8 次作答中的成功次数", color=GRAY)
    g.save("distribution.svg")


if __name__ == "__main__":
    gains()
    histograms()
