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
