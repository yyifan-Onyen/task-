from collections import Counter

import numpy as np
import pytest

from tgte.core import digest, load_spec, read
from tgte.diagnostics import empirical_null
from tgte.evolve import METHODS, select_arms
from tgte.expanded import ablate
from tgte.freeze import always_detail
from tgte.metrics import localization
from tgte.solve import prompt
from tgte.study import key, screen


def test_navigation_is_public_and_uniform():
    obs = "[button] < Prev [button_]\nClear text"
    r = dict(
        task=dict(navigation="verify-v2"), frames=[dict(obs=obs, page="secret", asin="SECRET")], steps=[]
    )
    guided = prompt(r)
    assert "click[< Prev]" in guided and "SECRET" not in guided and "secret" not in guided
    assert guided == prompt(dict(r, frames=[dict(obs=obs)]))
    assert "click[< Prev]" not in prompt(dict(r, task={}))
    r["frames"][0]["obs"] += "\n[button] Buy Now [button_]"
    assert "button is absent" not in prompt(r)


def test_always_detail_does_not_read_trajectories(monkeypatch):
    monkeypatch.setattr("tgte.freeze.product", lambda a: {"Title": a})
    menu = [
        dict(valid=True, edit=dict(field="title", value="rose oil")),
        dict(valid=False, edit=dict(field="description", value="fresh scent")),
        dict(
            valid=True, edit=dict(field="features", value="rose oil"), eligible_in_search=["Buy Rose Oil"]
        ),
        dict(
            valid=True, edit=dict(field="features", value="rose scent"), eligible_in_search=["Buy Rose Oil"]
        ),
    ]
    assert always_detail(menu) == [3]
    assert always_detail(menu[:-1]) == []


def test_ablation_uses_common_verified_options():
    t = dict(id="44")
    menu = [
        dict(valid=True, edit=dict(field=f), u=u, errors=err, cost=c)
        for f, u, err, c in [("title", 0, 0, 0), ("option", 0, 0, 1), ("description", 1, 1, 2)]
    ]
    menu.append(dict(valid=False, edit=dict(field="features"), u=1, errors=0, cost=2))
    selected = ablate(t, menu, {"trajectory": [0]})
    assert selected["trajectory"] == [0]
    assert selected["decision-evidence"] == [1]
    assert selected["no-cost"] == [0]
    assert selected["success-only"] == selected["cost-only"] == [2]
    assert selected["random"][0] in range(3)
    assert selected == ablate(t, menu, {"trajectory": [0]})


def attempts(s):
    return [dict(ok=(c == "1")) for c in s]


def test_nested_screens_preserve_proposal_order_and_fallback():
    task = {"id": "13", "below": 100}
    edits = [dict(field="max_cents", value=x) for x in (11, 22)]
    parent, x, y = [key(dict(task=task, edit=e)) for e in [None] + edits]
    probe = {parent: attempts("11001100")}
    menu = dict(
        task=task,
        options=[dict(valid=True, q=1.0, edit=e) for e in edits],
        source=digest(probe[parent]),
        selected={a: [0, 1] for a in METHODS},
    )
    scored = {parent: attempts("11111111"), x: attempts("11101111"), y: attempts("00001000")}
    old, _ = select_arms([menu], [task], probe, scored, n=4, m=1, local=())
    new, _ = select_arms([menu], [task], probe, scored, local=())
    assert old["Text-only"] == [edits[0]] and new["Text-only"] == [edits[1]]
    scored[y] = attempts("00000000")
    fallback, _ = select_arms([menu], [task], probe, scored, local=())
    assert fallback["Text-only"] == [None]


def test_null_denominator_and_once_per_family():
    a, b, c = (("a", ""), ("b", ""), ("c", ""))
    parent = {a: attempts("0000"), b: attempts("1111"), c: attempts("1100")}
    child = {a: attempts("1010"), b: attempts("0100"), c: attempts("0000")}
    z = empirical_null(parent, child, child, 4, 1)
    assert z["eligible"] == 2 and z["false_positives"] == 1
    assert z["rate"]["estimate"] == 0.5


def test_all_zero_sensitivity_keeps_all_seeds():
    e = dict(field="title", value="gold tea")
    tasks = [dict(id=str(i)) for i in range(3)]
    arms = dict(Seed=[None] * 3, test=[e, e, None])
    s = {"model": dict(Seed=np.array([1.0, 1.0, 1.0]), test=np.array([0.0, 0.0, 1.0]))}
    q = localization(dict(tasks=tasks, arms=arms), s, {("1", digest(e))})["test"]
    assert q["all_B_zero_ids"] == ["0"]
    assert q["metrics"]["model"]["drop_without_joint_zeros"]["estimate"] == pytest.approx(1 / 3)


def test_expanded_pool_freeze():
    spec = load_spec("results/expanded/frozen.json")
    assert len(spec["tasks"]) == 60
    assert {t["navigation"] for t in spec["tasks"]} == {"verify-v2"}
    assert Counter(t["category"] for t in spec["tasks"]) == dict(
        beauty=15, electronics=15, fashion=6, garden=12, grocery=12
    )
    ids = {t["id"] for t in spec["tasks"]}
    for name in ("pilot", "diagnostic"):
        assert not ids.intersection(read(f"configs/{name}.json"))
    assert len(spec["variants"]) == len(set(map(key, spec["variants"])))
    for a in METHODS + tuple(spec["legacy"]):
        m = spec["legacy_m"] if a in spec["legacy"] else spec["m"]
        for slots, edit in zip(spec["selection"][a], spec["arms"][a], strict=True):
            assert len(slots) <= 2
            assert all(c["keep"] == (c["valid"] and screen(c["parent"], c["child"], m)) for c in slots)
            assert edit == next((c["edit"] for c in slots if c["keep"]), None)
    pairs = spec["matched"]["matches"]
    assert len(pairs) == len({p["id"] for p in pairs}) == 20
    for p in pairs:
        assert len(p["eligible"]) >= 2
        assert p["left"]["eligible_in_search"] == p["right"]["eligible_in_search"]
        assert p["left"]["edit"]["field"] == "title"
        assert p["right"]["edit"]["field"] in ("description", "features")
        for side in ("left", "right"):
            assert p[side]["valid"] and p[side]["witness"] in p["eligible"]


def test_rebalance_preserves_batch_keys_and_resumes(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from tgte import solve

    variants = [dict(task=dict(id=str(i)), edit=None) for i in range(23)]
    monkeypatch.setattr(solve, "model_info", lambda name, seed: dict(policy=name))
    monkeypatch.setattr(solve, "Browser", nullcontext)
    monkeypatch.setattr(solve, "Model", lambda info: None)

    def rollout(model, browser, jobs):
        return [dict(j, ok=False) for j in jobs]

    monkeypatch.setattr(solve, "rollout", rollout)
    args = (variants, "eval", "8b-lora")
    solve.execute(*args, tmp_path / "single")
    for shard in [2, 0, 1]:
        solve.execute(*args, tmp_path / "multi", batch_shard=shard, batch_shards=3)
    files = sorted((tmp_path / "multi").glob("*.json"))
    assert len(files) == 6
    for f in files:
        a, b = read(f), read(tmp_path / "single" / f.name)
        assert a["key"] == b["key"] and a["rows"] == b["rows"]
    monkeypatch.setattr(solve, "Model", lambda info: pytest.fail("reloaded a complete job"))
    solve.execute(*args, tmp_path / "multi")


def test_published_null_is_a_paired_count():
    stats = read("results/expanded/diagnostics.json")
    old, calibrated = stats["empirical_null"]
    assert (old["eligible"], old["false_positives"]) == (44, 13)
    assert (calibrated["eligible"], calibrated["false_positives"]) == (48, 1)
    for r in (old, calibrated):
        for obs in r["by_seed"]:
            assert obs["passed"] == any(screen(obs["parent"], obs[a], r["m"]) for a in ("probe", "null"))
    assert stats["common_null"]["eligible"] == 44
    assert stats["common_null"]["calibrated"] == 1


def test_replay_and_secondary_estimates():
    from tgte.study import interval

    pool = load_spec("results/expanded/frozen.json")
    s = read("results/expanded/summary.json")
    a = read("results/expanded/replay.json")["replayed"]
    assert a["eval"] == len(pool["policies"]) * 8 * len(pool["variants"])
    assert a["probe"] == a["null"] == 8 * len(pool["tasks"])
    assert a["screen"] == 253 * 8 and a["witnesses"] == 895 and a["matched_witnesses"] == 40
    for m in pool["policies"]:
        assert s["cost"]["eval/" + m]["episodes"] == 8 * len(pool["variants"])
        d = s["matched"][m]
        assert d["list_minus_detail"] == interval(
            [(r["list"]["wins"] - r["detail"]["wins"]) / 8 for r in d["by_seed"]]
        )
        assert d["list"]["episodes"] == d["detail"]["episodes"] == 160
        for arm in ("outcome-only", "random", "always-detail"):
            expected = (
                s["models"][m]["decision-evidence"]["drop"]["estimate"]
                - s["models"][m][arm]["drop"]["estimate"]
            )
            assert s["contrasts"][m + " decision-evidence drop minus " + arm]["estimate"] == pytest.approx(
                expected
            )
    assert s["pool_sha256"] in open("results/expanded/index.html").read()
