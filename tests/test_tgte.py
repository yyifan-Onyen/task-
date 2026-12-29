from itertools import product

import pytest

from tgte.core import contains, digest, instruction, load_spec, order, passes, read, write
from tgte.evolve import history, rank, to_screen
from tgte.report import null_peak, null_probability, selection
from tgte.solve import jobs_for, prompt
from tgte.study import control, interval, original, save_spec, screen

TASK = dict(
    id="1",
    original="Sardines below 30 dollars",
    terms=["sardines", "wild caught"],
    title="sardines",
    below=3000,
)
ORDER = dict(
    asin="A",
    title="Wild-caught sardines",
    options={},
    cents=1234,
    features="BPA free",
    description="sardines",
)


def test_only_public_requirements():
    edit = dict(field="features", value="bpa free")
    assert passes(TASK, ORDER, edit)
    assert passes(TASK, dict(ORDER, asin="B"), edit)
    assert not passes(TASK, None, edit)
    assert not passes(TASK, dict(ORDER, title="Wild caught tuna"), edit)
    assert not passes(TASK, dict(ORDER, description="bpa free", features="bpa"), edit)
    assert passes(TASK, dict(ORDER, features="bpa"))
    assert instruction(TASK, edit).startswith(instruction(TASK))
    assert "bpa free" in instruction(TASK, edit)
    assert not contains("unsalted", "salted")


def test_price_range_and_strict_versus_inclusive():
    p = dict(
        asin="A", Price="$5.99 to $12.34", Title=ORDER["title"], BulletPoints=["BPA free"], Description=""
    )
    o = order(p, {})
    assert o["cents"] == 1234
    assert passes(TASK, o, dict(field="max_cents", value=1234))
    assert not passes(TASK, o, dict(field="max_cents", value=1233))
    assert not passes(TASK, dict(o, cents=3000))
    for cents in range(2998, 3002):
        o["cents"] = cents
        assert passes(TASK, o) == passes(TASK, o, control(TASK))


def test_option_must_be_selected():
    edit = dict(field="option", key="color", value="blue")
    assert not passes(TASK, ORDER, edit)
    assert passes(TASK, dict(ORDER, options={"color": "Blue"}), edit)
    assert not passes(TASK, dict(ORDER, options={"size": "blue"}), edit)


def test_freeze_and_tamper(tmp_path):
    p = tmp_path / "pool.json"
    base = original([TASK])
    save_spec(p, base + base)
    assert load_spec(p)["variants"] == base
    with pytest.raises(RuntimeError):
        save_spec(p, [])
    write(p, dict(read(p), variants=[]))
    with pytest.raises(ValueError):
        load_spec(p)


def test_screen_null_and_shared_parent():
    assert not screen(8, 0) and not screen(4, 1) and screen(5, 1) and screen(8, 4)
    triples = list(product(range(3), repeat=3))
    w = [1, 2, 1]
    num = sum(w[a] * w[b] * w[c] for a, b, c in triples if screen(a, b, 1) or screen(a, c, 1))
    assert null_probability(0.5, 2, 1) == pytest.approx(num / (3 * 4 * 4))
    assert null_peak(4, 1)["rate"] == pytest.approx(0.50116, abs=1e-5)
    assert null_peak(8, 4)["rate"] < 0.07 < null_peak(8, 3)["rate"]


def test_random_streams_and_pairing():
    variants = original([TASK])
    batches = [
        list(jobs_for(variants, p, m))
        for p, m in (("probe", "32b"), ("screen", "32b"), ("eval", "4b"), ("eval", "4b-lora"))
    ]
    assert len({j["seed"] for b in batches for j in b}) == 32
    assert interval([0, 0, 0]) == dict(estimate=0.0, ci95=[0.0, 0.0])
    assert interval([1, 0, 0, 0, 0])["estimate"] == 0.2


def test_visibility_masks():
    row = dict(
        frames=[dict(obs="visible", done=False, asin="unseen"), dict(obs="page", done=False)],
        steps=[dict(raw="search[probe]", action="search[probe]")],
        repeat=0,
        ok=False,
        witness="SECRET",
        native=0.1234,
    )
    assert history([row], "Text-only") == ""
    assert "probe" not in history([row], "Outcome-only")
    assert "probe" in history([row], "Free-edit")
    assert "unseen" not in prompt(row) and "SECRET" not in prompt(row) and ".1234" not in prompt(row)


def test_penalty_and_cost():
    high = dict(errors=0, u=1, cost=2)
    assert rank(high) < rank(dict(high, u=0.5))
    assert rank(high) < rank(dict(high, cost=1))
    assert rank(dict(high, u=0.5)) < rank(dict(high, errors=1))


def test_invalid_and_empty_are_charged():
    edit = control(TASK)
    good = dict(valid=True, keep=True, edit=edit)
    bad = dict(good, valid=False, keep=False)
    spec = dict(
        tasks=[TASK, TASK], arms={"Text-only": [edit, None]}, selection={"Text-only": [[good, bad], []]}
    )
    s = selection(spec)["Text-only"]
    assert s["Y"] == 0.25 and s["I"] == 0.75 and s["empty"] == 2
    proposal = dict(
        task=TASK,
        options=[good, bad],
        selected={"Text-only": [0, 1], "Outcome-only": [0], "Free-edit": [], "TGTE w/o rules": []},
    )
    assert len(to_screen(proposal)) == 2


@pytest.mark.parametrize("folder", ["diagnostic", "pilot", "expanded"])
def test_published_results(folder):
    spec = load_spec(f"results/{folder}/frozen.json")
    report = read(f"results/{folder}/summary.json")
    assert digest(spec) == report["pool_sha256"]
    assert len(spec["tasks"]) == report["seeds"]
    assert report["versions"] == len(spec["variants"])
    for model in report["models"].values():
        for arm, edits in spec["arms"].items():
            stats = model[arm]
            assert stats["episodes"] == len(edits) * 8
            assert stats["wins"] + stats["failed_orders"] + stats["timeouts"] == stats["episodes"]
            if not any(edits):
                assert stats["drop"]["estimate"] == 0


@pytest.mark.parametrize("folder", ["diagnostic", "pilot", "expanded"])
def test_each_seed_matches_aggregate_and_fallback(folder):
    import csv

    spec = load_spec(f"results/{folder}/frozen.json")
    report = read(f"results/{folder}/summary.json")
    with open(f"results/{folder}/scores.csv") as f:
        rows = list(csv.DictReader(f))
    scores = {(r["model"], r["id"], r["arm"]): int(r["wins"]) / int(r["n"]) for r in rows}
    assert len(scores) == len(rows) == len(spec["tasks"]) * len(spec["arms"]) * 4
    for model, table in report["models"].items():
        for arm, edits in spec["arms"].items():
            drops = []
            for t, e in zip(spec["tasks"], edits, strict=True):
                diff = scores[model, t["id"], "Seed"] - scores[model, t["id"], arm]
                if not e:
                    assert diff == 0
                drops.append(diff)
            assert interval(drops) == table[arm]["drop"]


def test_search_equivalence_does_not_prove_catalog_equivalence():
    matches = read("results/pilot/pairs.json")["pairs"]
    assert any(not p["same_catalog_set"] for p in matches)
    for pair in load_spec("results/matched/frozen.json")["pairs"]:
        assert pair["same_catalog_set"] and pair["overlap"] == pair["left_count"] == pair["right_count"]
