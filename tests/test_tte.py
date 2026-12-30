import numpy as np
import pytest

from tgte.lete_house import unpack_edit
from tgte.tte_method import (
    Basis,
    Transfer,
    augment,
    calibrate,
    fit_rasch,
    matrix,
    rasch_difficulty,
    rasch_predict,
    target_only,
)
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS, Panel, sources
from tgte.tte_run import blocks


def test_source_exclusions_and_prefixes():
    for alias in ALIASES:
        for split in SPLITS:
            used = sources(alias, split)
            assert alias not in used
            assert len(used) == (4 if split == "family" else 5)
            if split == "family":
                assert not any(alias[0] == s[0] for s in used)
    panel = Panel.open("web")
    tests = []
    for fold in range(5):
        train, cal, test = panel.partition(fold)
        tests.extend(test)
        assert len(set(train) | set(cal) | set(test)) == 200
        pairs = panel.calibration(fold)
        assert len(set(map(tuple, pairs))) == max(BUDGETS)
        assert set(pairs[:, 0]) == set(cal)
        assert len(set(pairs[:32, 0])) == 32
    assert sorted(tests) == list(range(200))


def test_menu_inputs_and_seeds():
    panel = Panel.open("web")
    assert matrix(panel).shape[:2] == (200, 20)
    _, jobs, key = next(blocks("web", "g4", "table"))
    _, retests, other = next(blocks("web", "g4", "retest"))
    assert key != other
    assert len({j["seed"] for j in jobs + retests}) == 320
    for a, b in zip(jobs, retests, strict=True):
        assert a["instruction"] == b["instruction"] and a["repeat"] == b["repeat"]


def test_new_destination_is_explicit():
    path = "train/any-Apple-None-SinkBasin-10/game.tw-pddl"
    assert unpack_edit(path, ["heat"]) == ("Apple", "SinkBasin", ["heat"])
    assert unpack_edit(path, ["to:Fridge", "clean"]) == ("Apple", "Fridge", ["clean"])
    with pytest.raises(ValueError):
        unpack_edit(path, ["to:Fridge)"])


class Predictor:
    def __init__(self, slope):
        self.slope = slope

    def predict(self, x):
        return x @ self.slope


def test_centered_basis_and_calibration():
    x = np.eye(2)
    slopes = np.array([[0, 0.4], [0.2, 0], [0.4, 0.2], [0.3, 0.1]])
    basis = Basis.learn([Predictor(w) for w in slopes], x)
    g, v = basis.design(x)
    np.testing.assert_allclose(basis.z.mean(axis=0), 0, atol=1e-14)
    np.testing.assert_allclose(g[:, None] + v @ basis.z.T, slopes.T, atol=1e-12)
    np.testing.assert_allclose(calibrate(v, slopes[0] - g, penalty=0), basis.z[0], atol=1e-12)
    np.testing.assert_array_equal(calibrate(v[:0], np.array([])), [0, 0])
    t = Transfer(g[None], v[None], False)
    empty = (np.array([], dtype=int),) * 2
    p, z = t.predict(empty, np.array([]), [0], np.array([0.75]))
    np.testing.assert_allclose(p, 0.75 - g[None])
    assert not z.any()


def test_explanatory_rasch_and_target_only():
    x = np.arange(6).reshape(2, 3, 1)
    inp = augment(x, np.array([0.75, 0.5]))
    np.testing.assert_allclose(inp[:, 0, 0], [0.75, 0.5])
    scores = np.array([[0.9, 0.8, 0.7], [0.3, 0.2, 0.1]])
    fit = fit_rasch(inp, scores)
    d = rasch_difficulty(fit, inp)
    assert d[0, 0] < d[-1, -1]
    assert np.all(rasch_predict(d, np.ones_like(d), d) > rasch_predict(d, np.zeros_like(d), d))
    assert np.array_equal(target_only(inp[:0], np.array([]), inp), inp[..., 0])


def test_costs_include_repeated_parents_and_separate_expenses():
    from tgte.tte_select import METHODS, PROBES, cost

    for nt, width in [(40, 20), (20, 10)]:
        for k in BUDGETS:
            by_method = {m: cost(m, k, nt, nt, 3 * nt, width, 4) for m in METHODS}
            total = by_method["tte"]["target"]
            assert total == 8 * (nt + min(k, nt) + k)
            assert all(by_method[m]["target"] == total for m in PROBES)
            assert by_method["random"]["target"] == 0
            assert by_method["direct"]["source_test"] == nt * width * 8
            assert by_method["source_mean"]["source_test"] == nt * width * 8 * 4
            assert by_method["tte"]["source_train"] == nt * 3 * (width + 1) * 8 * 4
            assert by_method["shared"]["target"] == nt * 8
            assert by_method["target"]["source_train"] == 0
            assert all(c["evaluation"] == nt * 8 for c in by_method.values())


def test_inductive_selection_ignores_all_test_edit_scores():
    from tgte.tte_method import fit_sources
    from tgte.tte_select import PROBES, SourceFit, select_fold

    panel = Panel.open("web")
    train, _, test = panel.partition(0)
    pairs = panel.calibration(0)
    idx = np.unique(np.r_[test, pairs[:, 0]])
    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 20, 3))
    b = rng.random((6, 200))
    y = rng.random((6, 200, 20))
    models = fit_sources(x[train], b[:, train], y[:, train])
    s = sources("q4", "family")
    src = [ALIASES.index(a) for a in s]
    fit = SourceFit.train(s, models, x[train], b[src][:, train], y[src][:, train])
    args = (
        panel,
        0,
        "q4",
        fit,
        x,
        b[0, idx],
        b[src][:, test],
        y[src][:, test],
        y[0, pairs[:, 0], pairs[:, 1]],
    )
    out = select_fold(*args, lambda i, j: y[0, test[i], j])
    swapped = select_fold(*args, lambda i, j: 1 - y[0, test[i], j])
    assert out["calibration"] == pairs.tolist()
    for k in map(str, BUDGETS):
        a, b = out["budgets"][k], swapped["budgets"][k]
        assert a["predicted"] == b["predicted"]
        for m in a["decisions"]:
            if m not in PROBES:
                assert a["decisions"][m] == b["decisions"][m]
    assert out["budgets"]["0"]["decisions"]["tte"] == out["budgets"]["32"]["decisions"]["shared"]
