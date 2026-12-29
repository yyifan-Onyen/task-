"""Shared numeric conventions for the report, slides and inspection tables."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from tgte.exposure import table
from tgte.io import load
from tgte.study import protocol

ENV = {"alfworld": "ALFWorld", "sciworld": "ScienceWorld", "webshop": "WebShop"}
ARM = {"base": "原版", "baseline": "普通 GRPO", "self": "自主选点", "reference": "32B 选点"}
SHORT = {"base": "原版", "baseline": "普通", "self": "自主", "reference": "参考"}
ACCESS_LABELS = {
    "unvisited": "未抽到此题",
    "not_reached": "做过，未到此处",
    "reached_no_win": "到过，随后均失败",
    "reached_win": "到过，随后有成功",
}


def pct(v, digits=1):
    return f"{v * 100:.{digits}f}%"


def pp(v, digits=2):
    return (
        f"{100 * v:+.{digits}f}" if abs(v * 100) >= 0.5 * 10 ** (-digits) else f"{0:.{digits}f}"
    ).replace("-", "−")


def bounds(x, digits=2):
    return f"[{pp(x[0], digits)}, {pp(x[1], digits)}]"


def integer(v):
    return f"{v:,.0f}"


def magnitude(v):
    if abs(v) < 0.00005:
        return "相同"
    return ("高" if v > 0 else "低") + f" {abs(v) * 100:.2f} 个百分点"


def describe_direction(v):
    if abs(v) < 0.00005:
        return "持平"
    return ("增加" if v > 0 else "减少") + f" {abs(v) * 100:.2f} 个百分点"


def one(rows, **conditions):
    matched = [r for r in rows if all(r.get(k) == v for k, v in conditions.items())]
    if len(matched) != 1:
        raise ValueError(f"Expected exactly one row for {conditions}, found {len(matched)}")
    return matched[0]


class Study:
    def __init__(self, dir):
        self.plan = protocol()
        self.cells = [(m, e) for m in self.plan["models"] for e in self.plan["envs"]]
        self.data = load(dir / "summary.json")
        self.qa = load(dir / "simulator_checks.json")
        self.audit = load(dir / "audit.json")
        self.examples = load(dir / "examples.json")
        self.exposure = load(dir / "exposure.json")
        self.control = (
            load(dir / "deferral/summary.json") if (dir / "deferral/summary.json").exists() else None
        )
        self.repeat = (
            load(dir / "stability/summary.json") if (dir / "stability/summary.json").exists() else None
        )
        self.decoder = load(dir / "decoder_check.json")
        self.reissues = load(dir / "evaluation_replays.json")
        self.visits = load(dir / "handoffs.json")
        self.course = load(dir / "course_example.json")
        self.slide_pages = 15 + int(self.control is not None) + int(bool(self.course))
        self.read_alf(dir)
        selfs = {
            (r["model"], r["env"], r["seed"]): r["final_adapter"]
            for r in self.data["training"]
            if r["arm"] == "self"
        }
        assert len(self.decoder["details"]) == 12
        for r in self.decoder["details"]:
            if r["arm"] == "self":
                assert r["graph_captured_before_lora_restore"]
                assert r["adapter"] == selfs[r["model"], r["env"], r["seed"]]
            else:
                assert r["arm"] == "base" and r["adapter"] is None
        self.rows = defaultdict(list)
        for t in self.data["training"]:
            self.rows[t["model"], t["env"], t["arm"]].append(t)
        assert self.audit["full"] and len(self.rows) == 18 and all(len(r) == 3 for r in self.rows.values())
        self.principal = self.average("self", "baseline")
        self.principal_cells = [self.effect(m, e) for m, e in self.cells]
        assert len(self.exposure) == 54 * 18

    def average(self, first="self", second="baseline"):
        return one(self.data["macro"], first=first, second=second)

    def read_alf(self, directory):
        def counts(name):
            return [
                {k: (int(v) if v.isdigit() else v) for k, v in r.items()} for r in table(directory / name)
            ]

        self.alf = counts("alf_outcomes.csv")
        self.alf_pairs = counts("alf_discordant.csv")
        for model in self.plan["models"]:
            for arm in ["base", *self.plan["arms"]]:
                row = self.alf_rate(model, arm)
                rate = self.rate(model, "alfworld", arm)
                assert row["success"] == rate["wins"] and row["n"] == rate["trials"]
                for k in ("success", "n", "no_pickup"):
                    assert row[k] == sum(self.alf_rate(model, arm, scope)[k] for scope in ("tool", "other"))
            comparisons = self.effect(model, "alfworld")["paired"]
            for arm, k in [("baseline", "losses"), ("self", "wins")]:
                assert one(self.alf_pairs, model=model, winner=arm)["n"] == sum(x[k] for x in comparisons)

    def alf_rate(self, model, arm, scope="all"):
        return one(self.alf, model=model, arm=arm, scope=scope)

    def replay_total(self, key, *, part, env=None):
        return sum(
            r[key]
            for r in self.reissues["details"]
            if r["part"] == part and (env is None or r["env"] == env)
        )

    def access_rows(self, arm):
        rows = []
        for key, label in ACCESS_LABELS.items():
            row = one(self.visits, arm=arm, condition="baseline_" + key)
            if row["positions"]:
                rows.append(dict(row, label=label, key=key))
        total = one(self.visits, arm=arm, condition="all")
        for k in ("positions", "signal_at_selected_positions", "immediate_at_selected_positions"):
            assert sum(r[k] for r in rows) == total[k]
        return rows

    def probe_rows(self, arm):
        labels = [
            ("first_contrast", "首步与回报均不同"),
            ("same_first", "首步相同，回报不同"),
            ("all_probes_win", "四次均成功"),
        ]
        rows = [dict(one(self.visits, arm=arm, condition=k), label=label) for k, label in labels]
        total = one(self.visits, arm=arm, condition="all")
        for key in (
            "positions",
            "signal_first_visit_positions",
            "signal_at_selected_positions",
            "immediate_first_visit_positions",
            "advances_to_origin_positions",
        ):
            assert sum(r[key] for r in rows) == total[key]
        return rows

    def recommendation(self):
        lo, hi = self.principal["joint_ci"]
        if lo > 0:
            return "自主组选点后平均成功率更高，使用前仍应计入准备成本。"
        if hi < 0:
            return "若目标是从头完成未见任务，本轮结果支持优先采用普通 GRPO。"
        return "若目标是从头完成未见任务，本轮建议优先用普通 GRPO，省去选点和试做成本。"

    def rate(self, m, e, arm, pop="main"):
        return one(self.data["rates"], model=m, env=e, arm=arm, population=pop)

    def per_seed(self, m, e, arm, pop="main"):
        return sorted(
            [
                r
                for r in self.data["test_by_seed"]
                if r["model"] == m and r["env"] == e and r["arm"] == arm and r["population"] == pop
            ],
            key=lambda r: r["seed"] or 0,
        )

    def effect(self, m, e, first="self", second="baseline", pop="main"):
        return one(self.data["contrasts"], model=m, env=e, first=first, second=second, population=pop)

    def start(self, m, e):
        return one(self.data["initial"], model=m, env=e)

    def pick(self, m, e, a="self"):
        return one(self.data["selection"], model=m, env=e, arm=a)

    def runs(self, arm=None):
        return [r for r in self.data["training"] if arm is None or r["arm"] == arm]

    def total(self, key, arm=None):
        return sum(r[key] for r in self.runs(arm))

    def cell_total(self, m, e, arm, key):
        return sum(r[key] for r in self.rows[m, e, arm])

    def cell_mean(self, m, e, arm, key):
        return mean(r[key] for r in self.rows[m, e, arm])

    def share(self, m, e, arm, key, denominator="groups"):
        return self.cell_total(m, e, arm, key) / self.cell_total(m, e, arm, denominator)

    def prep_total(self, key, arm=None):
        if arm is None:
            return sum(r[key] for r in self.data["initial"])
        return sum(r[key] for r in self.data["selection"] if r["arm"] == arm)

    def encounter(self, m, e, arm, key="encounters", target="self", cohort="all", phase="all"):
        rows = [
            r
            for r in self.exposure
            if (r["model"], r["env"], r["arm"], r["target_selector"], r["cohort"], r["phase"])
            == (m, e, arm, target, cohort, phase)
        ]
        assert len(rows) == 3
        return sum(r[key] for r in rows)

    def frequency(self, m, e, arm, key="encounters", **scope):
        return (
            self.encounter(m, e, arm, key, **scope) * 1e5 / self.encounter(m, e, arm, "generated", **scope)
        )

    def average_frequency(self, arm, key="encounters", **scope):
        return mean(self.frequency(m, e, arm, key, **scope) for m, e in self.cells)

    def signal_change(self, m, e):
        name = "active_groups_per_100k"
        return self.cell_mean(m, e, "self", name) - self.cell_mean(m, e, "baseline", name)

    def decile(self, arm, n, key, denominator):
        values = []
        for m, e in self.cells:
            rows = [
                r
                for r in self.data["curve"]
                if r["decile"] == n and r["model"] == m and r["env"] == e and r["arm"] == arm
            ]
            assert len(rows) == 3
            values.append(sum(r[key] for r in rows) / sum(r[denominator] for r in rows))
        return mean(values)

    def avg_change(self, a, b):
        return self.mean_rate(a) - self.mean_rate(b)

    def eval_size(self, env, part="test"):
        row = one(self.audit["evaluation"], env=env, model="4b", arm="base", part=part)
        return row["episodes"]

    def hours(self):
        return sum(self.prep_total(k) for k in ["selector_elapsed", "initial_seconds"]) / 3600

    def mean_rate(self, arm):
        return mean(self.rate(m, e, arm)["success"] for m, e in self.cells)

    def effect_name(self, effect):
        return effect["model"].upper() + " " + ENV[effect["env"]]

    def extremes(self):
        return min(self.principal_cells, key=lambda r: r["delta"]), max(
            self.principal_cells, key=lambda r: r["delta"]
        )

    def sign_count(self):
        return (
            sum(r["delta"] > 1e-10 for r in self.principal_cells),
            sum(r["delta"] < -1e-10 for r in self.principal_cells),
        )

    def conclusion(self):
        p, n = self.sign_count()
        if p == 6:
            return "六个组合的成功率点估计均高于普通 GRPO"
        if n == 6:
            return "六个组合的成功率点估计均低于普通 GRPO"
        if p == 0 and n == 0:
            return "六个组合的成功率点估计均持平"
        common = f"{p} 个组合更高，{n} 个更低"
        return common + (f"，{6 - p - n} 个持平" if p + n < 6 else "")

    def uncertainty(self):
        lo, hi = self.principal["joint_ci"]
        if lo <= 0 <= hi:
            return "同时重抽训练种子和任务得到的区间覆盖零，尚不能确认平均改善。"
        if hi < 0:
            return "同时重抽训练种子和任务得到的区间低于零，本轮平均结果偏向普通 GRPO。"
        return "同时重抽训练种子和任务得到的区间高于零，本轮平均结果偏向自主选点。"

    def equal_cells(self, key, arm):
        return mean(self.cell_mean(m, e, arm, key) for m, e in self.cells)
