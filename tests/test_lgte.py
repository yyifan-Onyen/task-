import numpy as np
import pytest

from tgte.core import instruction, load_spec, meets, passes, read
from tgte.latent_check import folds
from tgte.lgte_audit import near_miss
from tgte.lgte_cv import compose, decision, gram, ridge, score, shuffled_indices
from tgte.lgte_extract import atoms, parents
from tgte.lgte_pool import typical
from tgte.lgte_screen import RESULT
from tgte.linked import listed_order


def test_frozen_design():
    pool = parents()
    source = load_spec(RESULT / "screen.json")["variants"]
    previous = set(read("configs/expanded.json"))
    assert len(source) == 338
    assert {v["task"]["id"] for v in source}.isdisjoint(previous)
    assert sum(len(atoms(g)) for g in pool.values()) == 627
    witness = read(RESULT / "witnesses.json")
    for idx, group in pool.items():
        assert [len(v["edit"]) for v in group] == [1, 1, 2, 2]
        for v, w in zip(group, witness[idx], strict=True):
            assert v["edit"] == w["edit"] and w["witness"] in w["eligible"]
            assert 0 < len(w["actions"]) <= 12
            assert np.allclose(w["simple"][-3:], [len(w["eligible"]), min(w["ranks"]), np.mean(w["ranks"])])


def test_ranges_and_conjunction():
    t = dict(original="Buy a pen", terms=["pen"], title="pen", below=1100)
    edits = [dict(field="max_cents", value=1000), dict(field="features", value="deep blue")]
    p = dict(asin="xyz", Price="$10.00 to $5.00", Title="Pen", BulletPoints=["Deep-blue!"], Description="")
    o = listed_order(p, {})
    assert o["cents"] == 1000
    assert passes(t, o, edits)
    assert not passes(t, None, edits)
    assert not meets(dict(o, features="blue"), edits)
    assert all(near_miss(t, edits, o, i) for i in (0, 1))
    assert instruction(t, edits).endswith(
        'The listed price must be at most $10.00. The features must include the phrase "deep blue".'
    )


def test_anchor():
    rows = [dict(ok=i > 0, repeat=i, frames=[dict(asin=a)]) for i, a in enumerate("AAABBBACA")]
    assert typical(rows)["repeat"] == 1
    assert typical(rows[:-1])["repeat"] == 1
    assert typical(rows[:6])["repeat"] == 3


def test_heldout_groups_and_permutations():
    groups = np.repeat(np.arange(16), 4)
    for mask in folds(groups, 8, 2):
        assert set(groups[mask]).isdisjoint(groups[~mask])
    indices = np.array([[0, -1], [0, 1], [2, 3], [4, 5]])
    fields = np.array(list("aabbaa"))
    rng = np.random.default_rng(42)
    new = shuffled_indices(indices, fields, rng)
    assert new[0, 1] == -1 and new[0, 0] == new[1, 0]
    assert np.array_equal(fields[new], fields[indices])
    data = dict(indices=indices, fields=fields, directions=np.eye(6))
    left = np.arange(4) < 2
    z = compose(data, left, ~left, rng)
    assert not z[left, 2:].any() and not z[~left, :2].any()
    assert np.array_equal(z.sum(1), [1, 2, 2, 2])


def test_oof_gram_matches_primal():
    x = np.random.default_rng(0).normal(size=(30, 7))
    x[:20, 1] = 12
    y = np.arange(20) / 25
    z = np.delete(x, 1, axis=1)
    z = (z - z[:20].mean(0)) / z[:20].std(0) / np.sqrt(6)
    w = np.linalg.solve(z[:20].T @ z[:20] + 0.3 * np.eye(6), z[:20].T @ (y - y.mean()))
    result = ridge(gram(x, 20), y, 0.3)
    np.testing.assert_allclose(result, y.mean() + z[20:] @ w, atol=1e-10)


def test_paired_score_and_stopping_conditions():
    y = np.tile([0, 0.25, 0.5, 1.0], 10)
    r = score(y, np.stack([y * 0 + y.mean(), y, y[::-1]]), np.repeat(np.arange(10), 4))
    assert np.allclose(r[:, 0], 0) and np.allclose(r[:, 1], 1)
    ok = dict(gain=0.05, ci95=[0.001, 0.1], latent=0.35, permuted=0.34)
    assert decision(ok)["proceed"]
    for change in (dict(gain=0.04999), dict(ci95=[0, 0.10]), dict(permuted=0.35)):
        assert not decision(dict(ok, **change))["proceed"]


def test_final_gate_reconstructable():
    if not (RESULT / "gate.json").exists():
        pytest.skip("Only after the pilot")
    import csv

    with (RESULT / "oof.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = read(RESULT / "gate.json")
    gains = []
    for p in ("4b-lora", "8b-lora"):
        rr = [r for r in rows if r["policy"] == p]
        assert len(rr) == 480
        y = np.array([float(r["observed"]) for r in rr])
        for method in ("simple", "latent"):
            pred = np.array([float(r[method]) for r in rr])
            val = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
            assert val == pytest.approx(out[p][method])
        gains.append(out[p]["latent"] - out[p]["simple"])
    assert np.mean(gains) == pytest.approx(out["mean"]["gain"])
    assert decision(out["mean"])["proceed"] == out["proceed"]
