"""Generate the interval and frequency plots in the LETE paper."""

import json

from figures import GRAY, HERE, INK, LINE, ORANGE, TEAL, Plot

RESULT = HERE.parent / "results/lete"
web = json.loads((RESULT / "web-results.json").read_text())


def contrasts():
    g = Plot(274)

    def x(v):
        return 457 + 3830 * v

    for tick in range(-8, 5, 2):
        u = x(tick * 0.01)
        g.line(u, 31, u, 241, GRAY if not tick else LINE, 1.8 if not tick else 1)
        g.label(u, 262, f"{tick * 0.01:.2f}" if tick else "0", size=14, color=GRAY)
    g.label(139, 18, "平均偏差差值", anchor="end", size=14, color=GRAY)
    g.label(x(-0.044), 18, "LETE 较准", color=TEAL, bold=True)
    g.label(x(0.020), 18, "对照较准", color=INK, bold=True)
    for k, (key, label) in enumerate(
        [("prompt", "Prompted"), ("blind", "No-feedback"), ("random", "Random"), ("rule", "Rule")]
    ):
        y = 53 + k * 53
        g.label(127, y + 8, label, anchor="end", size=16, bold=True)
        for j, (s, color) in enumerate([("4b", INK), ("8b", TEAL)]):
            a = web[s]["contrasts"]["lete-" + key]["error"]
            z = y + j * 19 - 7
            left, right = map(x, a["ci95"])
            g.line(left, z, right, z, color, 2.4)
            for u in (left, right):
                g.line(u, z - 4, u, z + 4, color, 1.8)
            t = x(a["mean"])
            if j:
                g.items.append(f'<circle cx="{t}" cy="{z}" r="5.6" fill="{color}"/>')
            else:
                g.box(t - 5, z - 5, 10, 10, color)
            g.label(
                619,
                z + 5,
                f"{s.upper()}   {a['mean']:+.4f}",
                anchor="start",
                color=color,
                size=15,
                bold=True,
            )
    g.save("lete-differences.svg")


def outcomes():
    g = Plot(235)
    for j, key in enumerate(("4b", "8b")):
        start = 145 + j * 309
        g.label(start + 142, 19, key.upper(), size=17, bold=True)
        for k, (arm, label) in enumerate(
            [
                ("original", "Original"),
                ("random", "Random"),
                ("prompt", "Prompted"),
                ("rule", "Rule"),
                ("blind", "No-feedback"),
                ("lete", "LETE"),
            ]
        ):
            row = web[key]["methods"][arm]
            y = 34 + k * 28
            if j == 0:
                g.label(130, y + 15, label, anchor="end", size=15, bold=arm == "lete")
            x = start
            for field, color in [("zero", ORANGE), ("partial", TEAL), ("perfect", "#bbcedc")]:
                amount = row[field]["mean"]
                g.box(x, y, 284 * amount, 20, color)
                if amount >= 0.16:
                    g.label(
                        x + 142 * amount,
                        y + 15,
                        f"{amount:.0%}",
                        color=INK if field == "perfect" else "#ffffff",
                        size=14,
                    )
                x += 284 * amount
    for k, (name, color) in enumerate([("0 次", ORANGE), ("1–7 次", TEAL), ("8 次", "#bbcedc")]):
        g.box(204 + 176 * k, 213, 18, 14, color)
        g.label(231 + 176 * k, 226, name, anchor="start", size=15)
    g.save("lete-outcomes.svg")


if __name__ == "__main__":
    contrasts()
    outcomes()
