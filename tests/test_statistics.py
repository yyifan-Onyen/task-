import numpy as np
import pytest

from tgte.statistics import compare, macro, paired_bootstrap


def test_identical_policies_zero_interval_and_paired_seeds():
    x = [[1, 0, 0, 1], [0, 1, 1, 1]]
    same, t, c = compare(x, x, ["one", "one", "two", "two"], "sim", reps=800)
    assert same["delta"] == 0 and same["ci"] == [0, 0] and same["joint_ci"] == [0, 0]
    assert not t.any() and not c.any()
    d = np.array([[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]])
    a, b = paired_bootstrap(d, ["g"] * 4, "sim", reps=800)
    assert not a.any() and b.std() > 0.15


def test_stratified_fixed_composition_and_seed_sensitivity():
    x = [[1, 1, 0, 0], [1, 1, 1, 1]]
    y = [[0, 0, 1, 1], [0, 0, 0, 0]]
    r, t, b = compare(x, y, ["a", "a", "b", "b"], "sim", reps=4000)
    assert r["delta"] == 0.5 and r["ci"] == [0.5, 0.5]
    assert r["joint_ci"] == [0.0, 1.0] and r["leave_one"] == [0.0, 1.0]
    assert r["paired"][0]["wins"] == 2 and r["paired"][0]["losses"] == 2
    assert r["paired"][1]["mcnemar_exact"] == 0.125 and r["paired"][0]["mcnemar_exact"] == 1.0
    s, t2, b2 = compare(y, x, ["a", "a", "b", "b"], "sim", reps=4000)
    assert np.array_equal(-t, t2) and np.array_equal(-b, b2)
    assert macro([s, r], [t2, t], [b2, b])["joint_ci"] == [0.0, 0.0]


def test_pairs_with_unmatched_episodes_are_rejected():
    with pytest.raises(ValueError):
        compare([[0, 1]], [[1]], ["a"], "sim")
    with pytest.raises(ValueError):
        compare([[0, 0.5]], [[1, 0]], ["a", "b"], "sim")
    with pytest.raises(ValueError):
        paired_bootstrap([[0, 1]], ["a"], "sim")


def test_all_trials_of_a_structural_unit_travel_together():
    from tgte.statistics import grouped_interval

    row, draws = grouped_interval([1, -1, 1, -1], ["a"] * 4, ["s", "s", "t", "t"], "demo", reps=800)
    assert row["delta"] == 0 and row["blocks"] == 2
    assert row["ci"] == [0, 0] and not draws.any()
    row, draws = grouped_interval([1, 1, -1], ["a", "a", "b"], ["x", "x", "y"], "demo", reps=800)
    assert row["blocks"] == 2 and np.allclose(draws, 1 / 3)
    with pytest.raises(ValueError):
        grouped_interval([1, -1], ["a", "b"], ["t", "t"], "demo", reps=800)
