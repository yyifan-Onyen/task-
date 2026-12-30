"""These tests use no model weights, environment or local catalog."""

import csv
from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from tgte.core import K, N, instruction, load_spec, read
from tgte.link_build import MAIN, budget, compute, count_at_most, draw, variants
from tgte.link_pool import RESULT
from tgte.link_run import jobs_for, render
from tgte.link_stats import decision, paired
from tgte.linked import grade, money, question, upper_price

APPLE = dict(id="1", original="Buy an apple below 10 dollars", below=1000, terms=["apple"])
TEA = dict(id="2", original="Buy green tea below 20 dollars", below=2000, terms=["green tea"], title="tea")
A = dict(title="Apple", features="", description="", cents=350, asin="alternate")
B = dict(title="Tea", features="Green tea", description="", cents=650, asin="other")


def sample(task, start):
    key = task["id"]
    return dict(
        task=task,
        choices={key + "a": start, key + "b": start + 1, key + "c": start + 31},
        bought=[key + "c"],
        typical=[start + 31] * N,
        minimum=start,
        reference=start + 31,
    )


def test_descending_intervals():
    for text in ("$149.99", "$44.88 to $149.99", "$149.99 to $44.88"):
        assert upper_price(dict(Price=text)) == 14999
    assert money(9) == "$0.09"
    assert money(111) == "$1.11"


def test_public_binary_scoring():
    spec = dict(tasks=[APPLE, TEA], total=1000)
    assert grade(spec, [A, B]) == "success"
    assert grade(spec, [A, dict(B, cents=651)]) == "over_total"
    assert grade(spec, [A]) == "incomplete"
    assert grade(spec, [A, A]) == "wrong_item"
    assert grade(spec, [B, A]) == "wrong_item"
    assert grade(dict(tasks=[APPLE]), [dict(A, cents=1000)]) == "wrong_item"
    assert grade(dict(tasks=[APPLE, TEA], caps=[400, 600]), [A, B]) == "over_item_cap"
    assert grade(dict(tasks=[APPLE, TEA], cheaper=True), [A, dict(B, cents=350)]) == "not_cheaper"
    assert grade(dict(tasks=[APPLE, TEA], cheaper=True), [A, dict(B, cents=349)]) == "success"


def test_join_loose_split_order_and_caps():
    group = [sample(APPLE, 330), sample(TEA, 600)]
    info = compute(group, Fraction(1, 4))
    alone1, alone2, join, loose, split, link = list(variants(group, info, MAIN))
    assert alone1["tasks"] == [APPLE] and alone2["tasks"] == [TEA]
    for v in [join, loose, split, link]:
        assert v["tasks"] == [APPLE, TEA]
        text = question(v)
        assert text.index(instruction(APPLE)) < text.index(instruction(TEA))
    assert question(loose).replace(money(loose["total"]), money(link["total"])) == question(link)
    assert loose["total"] == 2998
    assert sum(split["caps"]) == link["total"] == 976
    for a, b in product(group[0]["choices"].values(), group[1]["choices"].values()):
        orders = [dict(A, cents=a), dict(B, cents=b)]
        assert grade(loose, orders) == grade(join, orders)
        if grade(split, orders) == "success":
            assert grade(link, orders) == "success"
    assert info["feasible"] >= info["split_feasible"] > 0
    assert compute([group[0], group[0]], Fraction(1, 4)) is None
    assert compute([dict(r, reference=r["minimum"]) for r in group], Fraction(1, 4)) is None
    assert compute([dict(r, typical=[r["minimum"]] * N) for r in group], Fraction(1, 4)) is None


def test_money_preserves_half_cent_medians():
    group = [dict(minimum=100, reference=101.5), dict(minimum=200, reference=205.5)]
    assert budget(group, Fraction(1, 4)) == (305, [101, 204])
    assert budget(group, Fraction(1)) == (300, [100, 200])
    assert budget(group, Fraction(1, 8))[0] > budget(group, Fraction(1, 2))[0]
    with pytest.raises(ValueError):
        draw([], 1, Fraction(1, 4))


def test_count_repeated_prices_and_nested_joins():
    for k in (2, 3, 4):
        values = [[11, 11, 15, 20]] * k
        assert count_at_most(values, 15 * k) == sum(sum(c) <= 15 * k for c in product(*values))
        pool = [sample(dict(APPLE, id=str(i)), 10 + i) for i in range(3 * k)]
        shuffled = draw(pool, 3, Fraction(1, 4), k=k)
        assert shuffled == draw(pool, 3, Fraction(1, 4), k=k)
        assert len({r["task"]["id"] for g in shuffled for r in g}) == k * 3


def test_message_visibility_and_sampling():
    v = dict(group="1+2", arm="join", tasks=[APPLE, TEA])
    pool = dict(name="pilot", variants=[v])
    jobs = list(jobs_for(pool, "8b"))
    assert len({j["seed"] for j in jobs}) == N
    assert all(j["limit"] == K * 2 for j in jobs)
    assert jobs[0]["seed"] != next(jobs_for(dict(pool, name="main"), "8b"))["seed"]
    frame = dict(obs=question(v), witness="SECRET", native=0.1234)
    text = render(dict(jobs[0], frames=[frame], steps=[]), None)
    assert "SECRET" not in text and "0.1234" not in text and question(v) in text
    assert "24 actions left" in text


def test_decision_and_zero_adjustment():
    rates = dict(join=np.ones(20), link=np.array([0] * 12 + [0.5] * 8))
    ds = paired(rates, rates["link"] == 0)
    assert ds["join-link-zero-adjusted"]["estimate"] == 0.2
    assert decision(ds["join-link"], 8, 20, "1/4") == "loosen"
    assert decision(ds["join-link"], 10, 20, "1/8") == "limit"
    assert decision(ds["join-link"], 11, 20, "1/8") == "main"
    assert decision({"ci95": [0.0, 0.2]}, 15, 20, "1/4") == "tighten"
    assert decision({"ci95": [-0.1, 0.2]}, 15, 20, "1/2") == "stop_close"


def test_published_pilot():
    spec = load_spec(RESULT / "pilot" / "frozen.json")
    assert len(spec["groups"]) == 20 and len(spec["variants"]) == 80
    assert len({t["id"] for v in spec["variants"] if v["arm"] == "link" for t in v["tasks"]}) == 40
    for row in spec["groups"]:
        assert 2 * row["over"] >= row["combinations"]
        assert row["feasible"] >= row["split_feasible"] >= 1
        assert sum(row["caps"]) == row["total"]
        assert len({tuple(w["asins"]) for w in row["witnesses"]}) == 2
        for w in row["witnesses"]:
            assert len(w["actions"]) <= 2 * K and w["cents"] <= row["total"]
    with (RESULT / "pilot" / "scores.csv").open() as f:
        scores = list(csv.DictReader(f))
    counts = Counter(r["arm"] for r in scores)
    assert set(counts.values()) == {20}
    report = read(RESULT / "pilot" / "summary.json")
    for arm in ("join", "link"):
        assert (
            sum(int(r["success"]) for r in scores if r["arm"] == arm) == report["mean_rates"][arm] * 20 * N
        )


def test_ablations_fix_order_and_enforce_binding():
    from tgte.link_ablation import conditions, extend_groups, relative
    from tgte.link_extend import extract

    pair = [sample(APPLE, 330), sample(TEA, 351)]
    assert relative(pair)["feasible"] == 2
    assert relative(pair[::-1]) is None
    alts = {v["arm"]: v for v, _ in conditions(pair)}
    assert alts["relaxed"]["total"] > alts["half"]["total"] > alts["tight"]["total"]
    assert alts["cheaper"]["cheaper"] and "total" not in alts["cheaper"]
    assert all(v["tasks"] == [APPLE, TEA] for v in alts.values())
    original = {r["task"]["id"]: r for r in pair}
    addons = [sample(dict(APPLE, id=str(i)), 200) for i in [3, 4]]
    baseline = dict(groups=[dict(group="1+2")])
    (_, three), (_, four) = list(extend_groups(baseline, original, addons))
    assert four[0][:3] == three[0] and three[0][:2] == pair
    assert extract(
        "i'd like a gluten free powder, and price lower than 30.00 dollars", [["gluten", "free"]]
    ) == dict(terms=["gluten free", "powder"], title="powder", navigation="verify-v2")
    assert extract("i want a cream without sugar, and price lower than 30.00 dollars", []) is None


def test_repeated_action_needs_unchanged_observation():
    from tgte.link_review import no_progress

    r = dict(frames=[dict(obs="unchanged")] * 4, steps=[dict(raw="click[Buy Now]")] * 3)
    assert no_progress(r)
    r["frames"][-1] = dict(obs="new page")
    assert not no_progress(r)


def test_main_and_budget_freezes():
    from tgte.core import digest

    main = load_spec(RESULT / "main/frozen.json")
    budget_pool = load_spec(RESULT / "budget/frozen.json")
    assert len(main["groups"]) == 60 and len(main["variants"]) == 360
    assert len({t["id"] for v in main["variants"] if v["arm"] == "link" for t in v["tasks"]}) == 120
    assert digest(main) == budget_pool["base_sha256"]
    assert Counter(v["arm"] for v in budget_pool["variants"]) == {
        "relaxed": 60,
        "half": 60,
        "tight": 60,
        "catalog": 42,
        "cheaper": 17,
    }
    specs = {(v["group"], v["arm"]): v for v in main["variants"]}
    for m, b in zip(main["groups"], budget_pool["groups"], strict=True):
        assert m["group"] == b["group"]
        g = m["group"]
        link = specs[g, "link"]
        assert specs[g, "loose"]["total"] == sum(t["below"] - 1 for t in link["tasks"])
        assert sum(specs[g, "split"]["caps"]) == link["total"] == m["total"]
        checks = b["checks"]
        assert (
            checks["tight"]["total"] <= checks["half"]["total"] <= m["total"] <= checks["relaxed"]["total"]
        )
        for item in (m, *checks.values()):
            assert item["over"] * 2 >= item["combinations"]
            assert item["feasible"] >= 2 and len(item["witnesses"]) == 2
            assert all(len(w["actions"]) <= 24 for w in item["witnesses"])


def test_pilot_control_reuse():
    pilot = load_spec(RESULT / "pilot/frozen.json")
    relaxed = load_spec(RESULT / "relaxed/frozen.json")
    for x, y in zip(pilot["variants"], relaxed["variants"], strict=True):
        if x["arm"] == "link":
            assert x["total"] < y["total"] and dict(x, total=y["total"]) == y
        else:
            assert x == y
    assert read(RESULT / "pilot/summary.json")["decision"] == "loosen"
    assert read(RESULT / "relaxed/summary.json")["decision"] == "main"


def test_main_csv_reproduces_report():
    out = RESULT / "main"
    with (out / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = read(out / "summary.json")
    groups = [g["group"] for g in load_spec(out / "frozen.json")["groups"]]
    rates = {(r["policy"], r["group"], r["arm"]): int(r["success"]) / N for r in rows}
    assert len(rows) == len(rates) == 60 * 6 * 4
    for row in rows:
        assert (
            sum(
                int(row[k])
                for k in (
                    "success",
                    "wrong_item",
                    "incomplete",
                    "over_total",
                    "over_item_cap",
                    "not_cheaper",
                )
            )
            == N
        )
    model_scores = {}
    for m in summary["models"]:
        values = {
            a: np.array([rates[m, g, a] for g in groups])
            for a in ("join", "loose", "split", "link", "separate-1", "separate-2")
        }
        values["separate"] = values.pop("separate-1") * values.pop("separate-2")
        assert {k: float(v.mean()) for k, v in values.items()} == summary["models"][m]["rates"]
        model_scores[m] = values
    avg = {a: np.mean([s[a] for s in model_scores.values()], axis=0) for a in summary["mean_rates"]}
    assert paired(avg, avg["link"] == 0) == summary["mean_differences"]
    assert summary["all_zero"] == [g for g, v in zip(groups, avg["link"], strict=True) if v == 0]
    assert read(out / "replay.json")["replayed"]["episodes"] == len(rates) * N
    for arms in read(out / "navigation.json").values():
        for arm, c in arms.items():
            if arm != "separate":
                assert c["passes_join"] == c["passes_loose"] >= c["passes_link"] >= c["passes_split"]
                assert c["passes_" + arm] == c["success"]


def test_ablation_estimates_use_paired_groups(tmp_path, monkeypatch):
    from tgte import link_ablation as module
    from tgte.core import write

    for name in ("main", "budget", "k3", "k4"):
        write(tmp_path / name / "frozen.json", read(RESULT / name / "frozen.json"))
    monkeypatch.setattr(module, "RESULT", tmp_path)

    def fixture_counts(pool, policy):
        count = 4 if pool["name"] == "main" else 3
        trials = {(v["group"], v["arm"]): Counter(success=count) for v in pool["variants"]}
        return trials, Counter(episodes=N * len(trials), seconds=1), dict(policy=policy)

    monkeypatch.setattr(module, "collect", fixture_counts)
    module.analyze("budget", workers=0)
    d = read(tmp_path / "budget/summary.json")["estimates"]
    assert d["link-half"]["groups"] == 60
    assert d["link-catalog"]["groups"] == 42
    assert d["link-cheaper"]["groups"] == 17
    assert d["link-tight"]["delta"]["estimate"] == 1 / 8
    assert "12.50" in (tmp_path / "budget/README.md").read_text()
    for name in ("k3", "k4"):
        module.analyze(name, workers=0)
        estimates = read(tmp_path / name / "summary.json")["estimates"]
        assert estimates["link-link_" + name]["delta"]["estimate"] == 1 / 8
        assert estimates["loose_" + name + "-link_" + name]["delta"]["estimate"] == 0
        assert all(e["groups"] == 60 for e in estimates.values())
    assert estimates["link_k3-link_k4"]["delta"]["estimate"] == 0


def test_length_freezes_preserve_prefix_budget_and_two_witnesses():
    old = load_spec(RESULT / "main/frozen.json")
    for k in (3, 4):
        new = load_spec(RESULT / f"k{k}/frozen.json")
        assert new["level"] == old["level"] == "1/4"
        assert len(new["groups"]) == 60 and len(new["variants"]) == 120
        assert {j["limit"] for j in jobs_for(new, "4b")} == {k * K}
        previous = [v for v in old["variants"] if v["arm"] == "link"]
        current = [v for v in new["variants"] if v["arm"] == "link"]
        loose = [v for v in new["variants"] if v["arm"] == "loose"]
        assert len({t["id"] for v in current for t in v["tasks"]}) == 60 * k
        for g, before, link, control in zip(new["groups"], previous, current, loose, strict=True):
            assert before["tasks"] == link["tasks"][:-1]
            assert link["tasks"] == control["tasks"] and len(link["tasks"]) == k
            assert link["group"] == control["group"] == g["group"]
            assert control["total"] == sum(t["below"] - 1 for t in link["tasks"])
            total, caps = budget(g["selection"], Fraction(new["level"]))
            assert link["total"] == g["total"] == total == sum(caps) <= control["total"]
            assert g["over"] * 2 >= g["combinations"] and g["feasible"] >= 2
            assert len({tuple(w["asins"]) for w in g["witnesses"]}) == 2
            for w in g["witnesses"]:
                assert len(set(w["asins"])) == k and len(w["actions"]) <= k * K
                assert w["cents"] <= total and len(w["replay_sha256"]) == 64
        old = new


def test_standalone_brief_reproduces_primary_results():
    from tgte.link_brief import render

    html = render()
    assert html == (RESULT / "index.html").read_text()
    assert html.count("<details ") == 60
    assert html.count('class="flag">标题疑点') == 25
    assert html.count("<em>全零</em>") == 17
    assert all(v in html for v in ("32.66%", "11.72%", "6.72%", "+5.00", "155,483"))
