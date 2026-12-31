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


@pytest.fixture(scope="module", autouse=True)
def limit_fixture_threads():
    # Hundreds of threads make the tiny tree and linear algebra fixtures slow
    # when pytest is run directly outside scripts/runtime.sh on a compute host.
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        yield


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


def test_offline_order_keeps_prices_options_phrases_and_intervening_words():
    from tgte.core import contains, passes
    from tgte.linked import listed_order
    from tgte.tte_evidence import expand, offline_purchase, project, vocabulary

    task = dict(below=2000, title="cream", terms=["eye cream", "vitamin C"])
    edit = [dict(field="features", value="silky finish"), dict(field="max_cents", value=1999)]
    option = dict(field="option", key="color", value="Red")
    menu = dict(task=task, choices=[dict(edit=edit), dict(edit=option)])
    words = vocabulary(menu)
    item = dict(
        asin="test",
        Price="$19.99 to $18.00",
        Title="eye care cream",
        Description="Premium eye-cream with Vitamin C",
        BulletPoints=["Silky", "finish"],
    )
    order = listed_order(item, {"color": "RED"})
    after = expand(order, project(order, words), words)
    assert not contains(after["title"], "eye cream")
    assert after["cents"] == 1999 and passes(task, after, [*edit, option])
    assert not passes(dict(task, below=1999), after)
    assert not passes(task, dict(after, options={}), option)
    assert not passes(task, after, dict(field="max_cents", value=1998))
    assert offline_purchase("unknown", {"done": False}) is None


def test_menu_inputs_and_seeds():
    panel = Panel.open("web")
    assert matrix(panel).shape[:2] == (200, 20)
    _, jobs, key = next(blocks("web", "g4", "table"))
    _, retests, other = next(blocks("web", "g4", "retest"))
    assert key != other
    assert len({j["seed"] for j in jobs + retests}) == 320
    for a, b in zip(jobs, retests, strict=True):
        assert a["instruction"] == b["instruction"] and a["repeat"] == b["repeat"]


@pytest.mark.parametrize(("env", "cap"), [("web", 48), ("alf", 24)])
def test_raw_sampling_check_distinguishes_token_limits_and_checks_receipts(tmp_path, env, cap):
    import gzip
    import json
    from hashlib import sha256

    from scripts.tte_verify_sampling import check_block
    from tgte.core import digest
    from tgte.tte_run import SETTINGS

    row = next(blocks(env, "g4", "retest"))[1][0]
    seed = int(digest([row["seed"], 0])[:15], 16)
    step = dict(input_tokens=16384 - cap, output_tokens=cap, truncated=0, seed=seed)
    row["steps"] = [step]
    block = dict(rows=[row], settings=SETTINGS, env=env, stage="retest", policy="g4", gpu="3")
    path = tmp_path / "log.json.gz"
    receipt = tmp_path / "log.json"

    def run(count=1):
        data = gzip.compress(json.dumps(block).encode())
        path.write_bytes(data)
        expected = sha256(data).hexdigest()
        receipt.write_text(json.dumps(dict(sha256=expected, episodes=1, actions=count)))
        return check_block(path, expected, env, "g4", "retest", [], [], receipt)

    device, totals, longest = run()
    assert device == "3" and longest == 16384 - cap
    assert totals["truncated_turns"] == 0 and totals["output_at_limit"] == 1
    with pytest.raises(AssertionError):
        run(count=2)
    for field in ("input_tokens", "output_tokens", "seed"):
        step[field] += 1
        with pytest.raises(AssertionError):
            run()
        step[field] -= 1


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
    assert (
        out["budgets"]["0"]["decisions"]["structural"]
        == out["budgets"]["32"]["decisions"]["structural_shared"]
    )
    assert (
        out["budgets"]["0"]["decisions"]["structural_unshared"]
        == out["budgets"]["0"]["decisions"]["parent"]
    )
    assert out["budgets"]["32"]["cost"]["structural_unshared"] == out["budgets"]["32"]["cost"]["tte"]


def test_repeated_parent_intervals_and_rank_identity():
    from tgte.tte_stats import bootstrap, corr, interval, within

    p = np.array([[0.25], [0.5], [1], [0.0]])
    q = np.array([[0.5], [0], [0.75], [0.875]])
    x = np.array([[0.5, 0.25, 0.5], [0.5, 0.5, 0.5], [0.125, 0.75, 0.875], [0, 0, 0.5]])
    y = np.array([[0.75, 0.5, 0.875], [0, 0.25, 0], [0.125, 0.75, 0.875], [0, 0, 0.25]])
    r = corr(x, y)
    assert r[0] == pytest.approx(np.corrcoef(x.ravel(), y.ravel())[0, 1])
    keep = (x + y) > 0
    assert corr(x, y, keep)[0] == pytest.approx(np.corrcoef(x[keep], y[keep])[0, 1])
    assert interval(corr(x, np.ones_like(y))) is None
    rank, count = within(x, y)
    assert count == 3
    np.testing.assert_allclose(rank, within(p - x, q - y)[0], equal_nan=True)
    np.testing.assert_allclose(bootstrap(len(x)).sum(1), 1)
    assert interval(rank)["undefined_draws"] > 0


def test_deviation_before_averaging_and_moderate_endpoints():
    from tgte.tte_results import chosen_scores, outcomes

    y = np.array([[[0, 0.5], [0.25, 1.0]], [[0.5, 0.75], [0.125, 0.5]]])
    selected = np.array([[0, 1], [1, 1]])
    samples = chosen_scores(y, selected)
    values = outcomes(samples)
    assert np.mean(values["deviation"][0]) == 0.5
    assert np.mean(samples[0]) == 0.5
    assert values["moderate"].sum() == 2
    assert outcomes(np.array([1, 2, 6, 7]) / 8)["moderate"].tolist() == [0, 1, 1, 0]


def test_house_folds_are_exclusive_and_goals_distinct():
    from tgte.tte_panel import floor

    panel = Panel.open("alf")
    assert len(panel.ids) == 100
    assert matrix(panel).shape[:2] == (100, 10)
    for f in range(5):
        sets = [{floor(panel.ids[i]) for i in idx} for idx in panel.partition(f)]
        assert all(not (a & b) for j, a in enumerate(sets) for b in sets[j + 1 :])
        assert len(set(panel.calibration(f)[:32, 0])) == 20
    for i, menu in panel.menus.items():
        dest = unpack_edit(i, [])[1]
        assert sum(unpack_edit(i, c["edit"])[1] != dest for c in menu["choices"]) == 5
        assert all(c["negatives"] >= 1 for c in menu["choices"])


def test_published_review_only_uses_task_information():
    from tgte.tte_review import sample

    selected = list(sample())
    assert len(selected) == len({row[0] for row in selected}) == 60
    assert all(c["witness"] in c["eligible"] for _, _, _, c in selected)


def test_budget_probes_are_counted_and_actually_compared():
    from tgte.tte_select import allocate, probes

    calls = []
    ranking = np.tile(np.arange(10), (20, 1))

    def query(i, indices):
        calls.extend((i, j) for j in indices)
        return np.array([0.0, 0.5, 0.25, 0.0, 0.0])[np.arange(len(indices))]

    for units in (0, 16, 20, 32, 40, 52, 84):
        calls.clear()
        counts = allocate(units, len(ranking))
        result = probes(ranking, units, query)
        assert not (counts == 1).any()
        assert len(set(calls)) == units
        assert np.array_equal(result, counts > 0)


def test_standalone_audit_recovers_all_schedules_from_actual_prefixes():
    from scripts.tte_verify import METHODS as EXPECTED
    from scripts.tte_verify import accounting
    from tgte.tte_select import METHODS, allocate, cost

    assert EXPECTED == set(METHODS)
    for n, width in [(40, 20), (20, 10)]:
        pairs = [(i % n, i // n) for i in range(64)]
        for ns in [4, 5]:
            for k in BUDGETS:
                for m in METHODS:
                    bill, slots = accounting(m, width, n, pairs[:k], ns)
                    assert bill == cost(m, k, n, n, 3 * n, width, ns)
                    assert slots == allocate(bill["candidates"] // 8, n).tolist()


def test_standalone_ranking_never_accesses_an_unpaid_trial():
    from scripts.tte_verify import select

    order, scores = [2, 0, 3, 1], [0.0, 0.125, 0.375, 0.625]
    read = {2: 0.75, 3: 0.25}
    assert select(scores, order, 0, None) == 2
    assert select(scores, order, 2, read.__getitem__) == 2
    read[3] = 0.5
    assert select(scores, order, 2, read.__getitem__) == 3
    with pytest.raises(KeyError):
        select(scores, order, 3, read.__getitem__)


def test_case_browser_retains_edit_indices_and_budgeted_trial_order():
    from scripts.tte_cases import indices, trial_ids
    from scripts.tte_verify import TRIAL

    assert [int(j, 20) for j in indices(list(range(20)))] == list(range(20))
    with pytest.raises(AssertionError):
        indices([-1])
    with pytest.raises(AssertionError):
        indices([20])
    costs = {m: {"candidates": 16} for m in TRIAL}
    budgets = {"32": {"cost": costs, "decisions": {m: [1, 2] for m in TRIAL}}}
    fixed = {m: [[0.0, 0.2, 0.5], [0.0, 0.2, 0.5]] for m in TRIAL.values()}
    record = {"predicted": fixed, "budgets": budgets}
    for pos, expected in ((0, "21"), (1, "")):
        tags = trial_ids(record, "web", "one", pos, 3, 2, [0, 4, 8])
        assert tags == [expected] * 4
    budgets["32"]["decisions"]["probe_shared"][0] = 0
    with pytest.raises(AssertionError):
        trial_ids(record, "web", "one", 0, 3, 2, [0, 4, 8])


def test_group_sensitivity_weights_preserve_design():
    from tgte.tte_robust import sample_weights

    panel = Panel.open("alf")
    w = sample_weights(panel, "by_floor")
    np.testing.assert_allclose(w.sum(1), 1)
    np.testing.assert_allclose(w[0], 0.01)
    web = Panel.open("web")
    assert (sample_weights(web, "no_conflicts")[0] > 0).sum() == 194
    assert (sample_weights(web, "no_flags")[0] > 0).sum() == 185


def test_orthogonal_repeatable_signal_and_paired_noise():
    from tgte.tte_effects import components, decomposition

    # Shared 0.1, family-specific ±0.05, and within-family ±0.01 contrasts.
    shared = np.array([-0.1, 0.1])
    family = np.repeat([0.05, -0.05, 0.0], 2)
    individual = np.tile([0.01, -0.01], 3)
    y = 0.5 + shared + (family + individual)[:, None, None] * np.array([-1.0, 1.0])
    y = np.broadcast_to(y, (6, 8, 2))
    parts = components(y)
    np.testing.assert_allclose(parts["family"][:, :, 1], np.tile(family[:, None], (1, 8)), atol=1e-12)
    d = decomposition(y, y)
    assert d["signal"]["shared"]["point"] == pytest.approx(0.01)
    assert d["signal"]["family"]["point"] == pytest.approx(np.mean(family**2))
    assert d["signal"]["individual"]["point"] == pytest.approx(0.0001)
    assert d["noise"]["point"] == pytest.approx(0)
    noisy = decomposition(y, y + np.array([0.02, -0.02]))
    assert noisy["noise"]["point"] == pytest.approx(0.0002)
    assert sum(v["point"] for v in noisy["fraction"].values()) == pytest.approx(1)


def test_edit_classes_partition_and_constant_prediction_control():
    from tgte.tte_effects import control, groups

    for env, count in [("web", 6), ("alf", 7)]:
        masks = groups(Panel.open(env))
        assert len(masks) == count and np.all(sum(masks.values()) == 1)
    rng = np.random.default_rng(42)
    y = rng.random((6, 12, 10))
    flat = np.broadcast_to(y.mean(-1, keepdims=True), y.shape)
    details = control(flat, y)["macro"]
    assert details["mse_minus_flat"]["point"] == pytest.approx(0)
    assert details["rank"] is None
    perfect = control(y, y)["macro"]
    assert perfect["mse_minus_flat"]["point"] == pytest.approx(-y.var(-1).mean())
    assert perfect["rank"]["point"] == pytest.approx(1)


def test_reproduce_screening_without_catalog_and_cross_fold_duplicates():
    from tgte.core import read
    from tgte.tte_inventory import describe, web_subsets
    from tgte.tte_pool import R
    from tgte.tte_robust import sample_weights

    for env in ["web", "alf"]:
        p = Panel.open(env)
        assert describe(p) == read(R / f"{env}-inventory.json")
    web = Panel.open("web")
    sub = web_subsets(web)
    assert sub["no_shared_product"] <= sub["no_shared_witness"]
    assert sub["no_pilot"] & sub["no_shared_product"] == sub["no_pilot_or_shared_product"]
    for k, members in sub.items():
        w = sample_weights(web, k)
        np.testing.assert_allclose(w.sum(1), 1)
        assert {web.ids[i] for i in np.flatnonzero(w[0])} == members


def test_svd_and_augmented_least_squares_agree_with_original_fit():
    from tgte.tte_restricted import LABELS, learn, training

    rng = np.random.default_rng(42)
    x = rng.normal(size=(10, 8, 4))
    source = [training(x, rng.random(10), rng.random((10, 8))) for _ in range(4)]
    b = rng.random(6)
    y = rng.random(4)
    t = rng.normal(size=(6, 8, 4))
    tx = augment(t, b)
    which = (np.arange(2, 6), np.arange(4))
    xx = np.vstack((t[:2].reshape(-1, 4), t[which]))
    obs = np.r_[np.repeat(b[:2], 8), b[2:]]
    for m in LABELS:
        ref = source[0][0][:, 1:] if m == "structural" else np.stack([s[0] for s in source])
        basis = Basis.learn([s[1][m] for s in source], ref)
        model = Transfer(*basis.design(t if m == "structural" else tx), m == "absolute")
        measured = y if m == "absolute" else b[2:] - y
        expected, _ = model.predict(which, measured, np.arange(2), b[:2])
        restricted = learn(source, m)(xx, obs, y, 16)
        np.testing.assert_allclose(restricted, expected.ravel(), atol=1e-12)


def test_dashboard_has_an_explicit_label_and_independent_cost_for_every_method():
    from scripts.tte_dashboard import NAMES, reduce_row
    from tgte.tte_select import METHODS, cost

    assert set(NAMES) == set(METHODS)
    repeated = {"point": 0.2, "ci95": [0.15, 0.25]}
    d = {m: repeated for m in ["deviation", "moderate"]}
    c = cost("probe_shared", 32, 40, 40, 120, 20, 4)
    row = reduce_row(dict(**d, tte_minus=d, cost_per_fold=c))
    assert row[0] == [832, 320, 80640, 0, 0, 0, 320, 512]
    assert row[1] == [0.2, 0.15, 0.25, 0.2, 0.15, 0.25]
    assert row[3] is None


def test_zero_diagnostic_uses_the_same_retest_for_both_splits():
    from copy import deepcopy

    from scripts.tte_dashboard import zero_reference
    from tgte.tte_panel import ALIASES

    score = {"mae": {"point": 0.125}, "mse": {"point": 0.0625}}
    row = {"cells": 4, "zero_cells": 3, "forecasts": {"zero": score}}
    raw = {s: {k: deepcopy(row) for k in ("macro", *ALIASES)} for s in ("agent", "family")}
    assert zero_reference(raw)["q4"] == dict(zeros=3, total=4, mae=0.125, mse=0.0625)
    raw["agent"]["q4"]["forecasts"]["zero"]["mae"]["point"] += 0.1
    with pytest.raises(AssertionError):
        zero_reference(raw)


def test_saturation_is_descriptive_and_stratification_uses_originals():
    from tgte.tte_coverage import availability, pooled, strata

    rng = np.random.default_rng(42)
    x = rng.integers(0, 9, size=(6, 14, 4)) / 8
    y = rng.integers(0, 9, size=x.shape) / 8
    x[:, :2] = 0
    y[:, 0] = 0
    y[:, 1] = [0.0, 0.125, 0.875, 1.0]
    y[:, 2] = [0.0, 0.25, 0.875, 1.0]
    masks = strata(rng.integers(0, 9, size=x.shape[:2]) / 8)
    values = availability(x, y)
    assert values["both_all_wrong"][:, 0].all()
    assert values["both_no_moderate"][:, 1].all()
    assert not values["retest_no_moderate"][:, 2].any()
    assert np.all(values["observed_min_deviation"][:, 2] == 0.25)
    for mask in masks.values():
        result = pooled(mask, values)
        assert result["pairs"] == mask.sum()
        for k, v in values.items():
            assert result["statistics"][k]["point"] == pytest.approx(v[mask].mean())
    assert pooled(np.zeros(x.shape[:2], bool), values) is None


def test_household_command_categories_read_native_feedback():
    from tgte.tte_actions import count

    row = dict(
        task=dict(id="train/any-Apple-None-Fridge-1/game.tw-pddl"),
        ok=True,
        steps=[
            dict(action=s)
            for s in ["take apple 1", "take apple 1 from table 2", "put apple 1 in/on fridge 1"]
        ],
        frames=[
            dict(obs=s)
            for s in [
                "room",
                "Nothing happens.",
                "You pick up the apple 1 from the table 2.",
                "You put the apple 1 in/on the fridge 1.",
            ]
        ],
    )
    r = count(row)
    assert r["take"] == 2 and r["missing_from"] == r["nothing"] == r["target_picked"] == 1
    row["frames"][2]["obs"] = "You pick up the tomato 1 from the table 2."
    with pytest.raises(AssertionError):
        count(row)


def test_portable_package_includes_native_implementations_and_records_permissions(tmp_path):
    from pathlib import Path
    from zipfile import ZipFile

    from scripts.tte_pack import add, build, dependencies

    files = dependencies([Path("tgte/native.py"), Path("tgte/tte_run.py")])
    assert {Path("scripts/download.py"), Path("tgte/lete_house.py"), Path("tgte/house.py")} <= files
    out = tmp_path / "test.zip"
    with pytest.raises(ValueError):
        build(out, environment="web")
    with pytest.raises(ValueError):
        build(out, raw=True, environment="../escape")
    with pytest.raises(ValueError):
        build(out, raw=True, tasks=True)
    assert not out.exists()
    with ZipFile(out, "w") as archive:
        add(archive, Path("scripts/tte.sh"), b"test")
        with pytest.raises(AssertionError):
            add(archive, Path("../escape"), b"")
    with ZipFile(out) as archive:
        assert archive.read("TTE/scripts/tte.sh") == b"test"
        assert archive.getinfo("TTE/scripts/tte.sh").external_attr >> 16 & 0o111 == 0o111


@pytest.mark.parametrize("env", ["web", "alf"])
def test_score_free_tasks_keep_reset_data_without_answers_or_witnesses(env):
    from scripts.tte_tasks import goal
    from tgte.core import instruction

    panel = Panel.open(env)
    m = panel.menus[panel.ids[0]]
    j = panel.width - 1
    c = m["choices"][j]
    original = m["task"]
    m["task"] = dict(original, hidden_answer="never include")
    c.update(predicted=0.999, retest_wins=8)
    row = goal(env, m, j)
    assert set(row) == {"env", "parent", "j", "task", "edit", "instruction"}
    assert row["task"] == original and row["parent"] == original["id"]
    assert row["edit"] == c["edit"]
    expected = instruction(original, c["edit"]) if env == "web" else c["instruction"]
    assert row["instruction"] == expected


def test_score_free_assignments_check_alignment_and_reject_negative_indices(monkeypatch):
    from types import SimpleNamespace

    from scripts import tte_tasks

    monkeypatch.setattr(tte_tasks, "ALIASES", ["q4"])
    monkeypatch.setattr(tte_tasks, "BUDGETS", [32])
    monkeypatch.setattr(tte_tasks, "SPLITS", ["family"])
    monkeypatch.setattr(tte_tasks, "METHODS", ["structural"])
    panel = SimpleNamespace(ids=["a", "b"], groups=[["a", "b"]], width=2)
    choices = {"structural": [1, 0]}
    fold = dict(fold=0, target="q4", test=[0, 1], budgets={"32": dict(decisions=choices)})
    frozen = {"family": {"q4": [fold]}}
    assert list(tte_tasks.assignments(panel, frozen)) == [
        ("family", "q4", 0, 32, "structural", "a", 1),
        ("family", "q4", 0, 32, "structural", "b", 0),
    ]
    for bad in ([-1, 0], [1, 2], [1, False], [1], [1, 0, 1]):
        choices["structural"] = bad
        with pytest.raises(ValueError):
            list(tte_tasks.assignments(panel, frozen))
    choices["structural"] = [1, 0]
    fold["test"].reverse()
    with pytest.raises(AssertionError):
        list(tte_tasks.assignments(panel, frozen))


def test_budget_frontier_keeps_failures_and_selects_lowest_actual_cost():
    from tgte.tte_costs import threshold_frequencies

    grid = np.array(
        [[0.4, 0.405, 0.41, 0.42, 0.4], [0.42, 0.39, 0.395, 0.42, 0.39], [0.37, 0.38, 0.35, 0.41, 0.39]]
    )
    assert threshold_frequencies(grid, [320, 448, 576], 0.4) == dict(
        observed=320, draws={"320": 1, "448": 2, "unreached": 1}
    )
    assert threshold_frequencies(grid, [320, 448, 576], 0.35) == dict(
        observed=None, draws={"576": 1, "unreached": 3}
    )


def test_cost_figure_aligns_actual_interactions_and_rejects_mismatched_comparisons():
    from xml.etree import ElementTree as ET

    from scripts.tte_curves import STYLES, chart

    def entry(c):
        return {
            "cost_per_fold": {"target": c},
            "deviation": {"point": 0.392},
            "tte_minus": {"deviation": {"point": 0.0, "ci95": [-0.02, 0.02]}},
        }

    data = {
        str(k): {"macro": {m: entry(n) for m in STYLES}}
        for k, n in zip(BUDGETS, [320, 448, 576, 832, 1152], strict=True)
    }
    svg = chart("WebShop", "整族留出", data)
    root = ET.fromstring(svg)
    assert root.get("role") == "img" and "1152 次 0.3920" in svg
    data["32"]["macro"]["probe_shared"]["cost_per_fold"]["target"] -= 1
    with pytest.raises(AssertionError):
        chart("WebShop", "整族留出", data)


def test_corrected_squared_distance_equals_cross_product_and_is_unbiased():
    from math import comb

    from tgte.tte_decisions import corrected_squared

    for n in (2, 4, 8, 16):
        w = np.arange(n + 1)
        risk = corrected_squared(w, n)
        assert risk[n // 2] < 0
        for k, risk_k in enumerate(risk):
            x = (np.arange(n) < k).astype(float) - 0.5
            assert np.outer(x, x)[~np.eye(n, dtype=bool)].mean() == pytest.approx(risk_k)
        for p in (0, 0.05, 0.25, 0.5, 0.75, 0.9, 1):
            weights = np.array([comb(n, k) * (p**k) * (1 - p) ** (n - k) for k in range(n + 1)])
            assert risk @ weights == pytest.approx((p - 0.5) ** 2, abs=1e-12)


def test_decision_switches_count_identical_better_worse_and_tied_separately():
    from tgte.tte_decisions import paired

    a, b = np.array([[1, 2, 3, 4]]), np.array([[1, 1, 1, 1]])
    x, y = np.array([[0, 4, 6, 6]]), np.array([[0, 1, 5, 2]])
    v = paired(a, b, x, y)
    assert [v[k] for k in ("total", "identical", "closer", "farther", "changed_tied")] == [4, 1, 1, 1, 1]
    assert v["deviation_reduction"] == 3 / 32 and v["deviation_increase"] == 1 / 32
    assert v["deviation_difference"]["point"] == -2 / 32
    with pytest.raises(AssertionError):
        paired(a, b, x, y + 1)


def test_independent_summary_check_resamples_aligned_parent_differences():
    from tgte.tte_check import paired_estimates

    values = {
        ("tte", "dev"): [0.25, 0.5, 0],
        ("control", "dev"): [0, 0.25, 0.25],
        ("structural", "dev"): [0.5, 0.5, 0],
    }
    draws = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3], [1, 1, 1]])
    x = paired_estimates(values, draws)
    v = x["control", "dev"]
    assert v.shape == (3, 3) and np.allclose(v[:, 0], [1 / 6, 1 / 12, 1 / 6])
    assert np.allclose(v[1, 1:], np.percentile([0.25, 0.25, -0.25, 1 / 12], [2.5, 97.5]))
    assert np.allclose(x["tte", "dev"][1], 0)
    assert np.allclose(x["structural", "dev"][2], 0)


def test_dashboard_compares_each_method_with_tte_for_the_same_model_and_task():
    from scripts.tte_dashboard import switching

    def obs(a, p, m, j, d):
        return dict(holdout="family", k="32", model=a, parent=p, method=m, j=j, deviation=d)

    rows = [
        obs("q4", "1", "tte", 1, 0.125),
        obs("q8", "1", "tte", 2, 0.5),
        obs("q8", "1", "target", 1, 0.125),
        obs("q4", "1", "target", 2, 0.25),
    ]
    z = switching(rows)["family"]["32"]
    assert z["macro"]["target"] == [0, 1, 1, 0]
    assert z["q8"]["target"] == [0, 0, 1, 0]
    with pytest.raises(AssertionError):
        switching(rows[:-1])


def test_zero_forecast_partitions_absolute_loss_without_reweighting_parents():
    from tgte.tte_reference import decompose

    y = np.array([[[0.0, 0.0], [0.25, 1.0]], [[0.0, 0.25], [0.75, 0.0]]])
    p = np.full_like(y, 0.25)
    row = decompose(y, {"tte": p})
    assert row["cells"] == 8 and row["zero_cells"] == 4
    assert row["zero_fraction"]["point"] == 0.5
    main, zero = [row["forecasts"][k] for k in ("tte", "zero")]
    assert main["mae_zero_part"]["point"] == 1 / 8
    assert main["mae_positive_part"]["point"] == 1.25 / 8
    assert main["mae"]["point"] == 2.25 / 8
    assert zero["mae"]["point"] == y.mean()
    assert zero["mse"]["point"] == (y**2).mean()
    assert zero["tte_minus"]["mae"]["point"] == 0
    assert decompose(y * 0, {"tte": p})["forecasts"]["tte"]["mae_positive_part"]["point"] == 0
    with pytest.raises(ValueError):
        decompose(y, {"tte": p[0]})
    with pytest.raises(ValueError):
        decompose(y, {"tte": p + 1})


@pytest.fixture
def cached_replay(tmp_path, monkeypatch):
    """Two recorded batches with successful native replay markers."""
    import hashlib

    from tgte import tte_audit
    from tgte.core import write

    work = tmp_path / "runs"
    results = tmp_path / "results"
    monkeypatch.setattr(tte_audit, "W", work)
    monkeypatch.setattr(tte_audit, "R", results)
    files = {}
    for i in range(2):
        part = f"web/base/q4/{i:04d}.json"
        data = (work / part).with_suffix(".json.gz")
        data.parent.mkdir(parents=True, exist_ok=True)
        data.write_bytes(f"logged batch {i}".encode())
        files[data.name] = hashlib.sha256(data.read_bytes()).hexdigest()
        write(work / "audit" / part, dict(sha256=files[data.name], episodes=8, actions=13))
    policy = dict(files=files, cost=dict(episodes=16, actions=26))
    write(results / "web-base.json", dict(policies=dict(q4=policy)))
    tte_audit.replay("web", "base", workers=1, every=1)
    return tte_audit, data, work / "audit" / part, results / "web-base-replay.json"


def test_replay_rechecks_raw_batches_and_markers_when_resuming(cached_replay):
    from tgte.core import read, write

    audit, log, marker, summary = cached_replay
    before = summary.read_bytes()
    archived = log.read_bytes()
    log.write_bytes(b"changed after replay")
    with pytest.raises(ValueError, match=log.name):
        audit.replay("web", "base", workers=1, every=1)
    log.unlink()
    with pytest.raises(FileNotFoundError):
        audit.replay("web", "base", workers=1, every=1)
    log.write_bytes(archived)
    write(marker, {**read(marker), "sha256": "0" * 64})
    with pytest.raises(ValueError, match=marker.name):
        audit.replay("web", "base", workers=1, every=1)
    assert summary.read_bytes() == before


def test_partial_replay_never_replaces_full_audit(cached_replay):
    from tgte.core import read

    audit, _, _, summary = cached_replay
    before = summary.read_bytes()
    assert read(summary)["totals"] == dict(episodes=16, actions=26)
    audit.replay("web", "base", workers=1, every=2)
    sample = read(audit.W / "audit" / "web-base-every-2.json")
    assert sample["blocks"] == 1 and sample["totals"] == dict(episodes=8, actions=13)
    assert summary.read_bytes() == before
    for workers, every in [(0, 1), (1, 0), (1, -1)]:
        with pytest.raises(ValueError):
            audit.replay("web", "base", workers=workers, every=every)
    assert summary.read_bytes() == before


def test_independent_transfer_audit_resamples_pairs_and_handles_ties():
    from itertools import permutations, product

    from scipy.stats import spearmanr

    from scripts.tte_verify_transfer import pair, verify_tree

    # Last two draws use one parent twice. The second parent has constant x.
    rows = np.array([[1, 1], [2, 0], [1, 1], [0, 2]])
    p, q = np.array([[4], [3]]), np.array([[3], [4]])
    x, y = np.array([[0, 2, 2], [1, 1, 1]]), np.array([[3, 0, 1], [0, 2, 1]])
    stats = pair(rows, p, q, x, y, trials=4)
    assert stats["counts"]["variable"] == stats["counts"]["tied_parents"] == 1
    assert np.isnan(stats["rank"][-1]) and np.isnan(stats["absolute"][-1])
    rank = spearmanr(x[0], y[0]).statistic
    assert verify_tree(dict(point=rank, ci95=[rank, rank], undefined_draws=1), stats["rank"], "rank") == 1
    with pytest.raises(AssertionError):
        verify_tree(dict(point=rank, ci95=[rank, rank]), stats["rank"], "rank")
    for idx, profile in enumerate(rows):
        if not profile[0]:
            continue
        i = np.repeat(np.arange(2), profile)
        for key, a, b in [("absolute", x[i], y[i]), ("delta", (p - x)[i], (q - y)[i])]:
            corr = np.corrcoef(a.ravel(), b.ravel())[0, 1]
            null = [np.corrcoef(a.ravel(), np.ravel(v))[0, 1] for v in product(*map(permutations, b))]
            assert stats[key][idx] == pytest.approx(corr)
            assert stats["shuffle_" + key][idx] == pytest.approx(np.mean(null))
            assert stats["aligned_gain_" + key][idx] == pytest.approx(corr - np.mean(null))


def test_independent_variation_check_distinguishes_common_family_and_private_edits():
    from scripts.tte_verify_transfer import variation

    d = np.array([-1, 1])[None, None, :]
    rows = np.array([[1, 1], [2, 0], [0, 2]])
    for name, amplitudes in [
        ("shared", [1] * 6),
        ("family", [1, 1, 0, 0, -1, -1]),
        ("individual", [1, -1, 1, -1, 1, -1]),
    ]:
        first = 4 + np.array(amplitudes)[:, None, None] * d * np.array([1, 2])[None, :, None]
        out = variation(rows, first, first)
        assert np.allclose(out["fraction"][name], 1)
        assert np.allclose(out["noise"], 0)
        assert np.allclose(
            out["signal"]["total"], np.mean(np.square(amplitudes)) * np.array([2.5, 1, 4]) / 64
        )
    same = np.full((6, 2, 3), 4)
    assert np.isnan(variation(rows, same, same)["fraction"]["shared"]).all()
