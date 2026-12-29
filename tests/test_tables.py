"""In-memory binary data for checking statistical plumbing. No study files are changed."""

from pathlib import Path

import pytest

from scripts import reproduce
from tgte.metrics import csv_file, evaluate_cell


def test_nested_test_populations_and_repeated_seeds(monkeypatch, tmp_path):
    plan = dict(
        models=["tiny"], envs={"sciworld": {}}, arms=["baseline", "self", "reference"], seeds=[1, 2, 3]
    )
    items = {"test": [("a", "A"), ("b", "B")], "extended": [("c", "A")]}

    def task_list(env, part):
        return [dict(id=k, family=f, env=env, limit=4) for k, f in items[part]]

    monkeypatch.setattr(reproduce, "tasks", task_list)
    source = []
    for arm in ["base", *plan["arms"]]:
        for seed in [None] if arm == "base" else plan["seeds"]:
            for part in ["test", "extended"]:
                for task, family in items[part]:
                    win = int(arm == "self" and (task == "a" or (task == "b" and seed == 2)))
                    source.append(
                        dict(
                            model="tiny",
                            env="sciworld",
                            arm=arm,
                            seed=seed,
                            part=part,
                            task_id=task,
                            family=family,
                            stratum=family,
                            success=win,
                            reward=win,
                            actions=3,
                            tokens=6,
                            at_limit=0,
                            opportunity=0,
                        )
                    )
    path = tmp_path / "test_episodes.csv.gz"
    csv_file(path, source)
    first = path.read_bytes()
    csv_file(path, source)
    assert first == path.read_bytes()
    ledger = reproduce.read_ledger(path, plan)

    def reader(m, e, a, s, parts):
        for part in parts:
            yield from ledger[m, e, a, s, part]

    runs, rates, contrasts = evaluate_cell(plan, "tiny", "sciworld", "main", reader)
    assert len(runs) == 10 and len(rates) == 4 and len(contrasts) == 3
    assert rates[0]["trials"] == 2 and rates[2]["trials"] == 6 and rates[2]["wins"] == 4
    assert contrasts[0][0]["delta"] == pytest.approx(2 / 3)
    assert [r["wins"] for r in contrasts[0][0]["paired"]] == [1, 2, 1]
    _, rates, contrasts = evaluate_cell(
        plan, "tiny", "sciworld", "full", reader, contrasts=[("self", "baseline")]
    )
    assert len(contrasts) == 1 and rates[2]["wins"] == 4 and rates[2]["trials"] == 9
    assert contrasts[0][0]["delta"] == pytest.approx(4 / 9)
    assert rates[2]["family_balanced_success"] == pytest.approx(5 / 12)
    source[-1]["task_id"] = "replaced"
    csv_file(path, source)
    with pytest.raises(AssertionError):
        reproduce.read_ledger(path, plan)


def test_control_deferral_uses_only_flat_unsolved_ids(tmp_path: Path):
    from scripts.deferral import expected
    from tgte.io import save

    selected = dict(original_wins=0, selected={"depth": 2}, initial_rewards=[0.0] * 4)
    flat = dict(original_wins=0, selected=None, initial_rewards=[-1.0] * 4)
    partial = dict(original_wins=0, selected=None, initial_rewards=[0.0, 0.0, 0.1, 0.0])
    save(tmp_path / "self/evidence.json.gz", dict(a=flat, b=selected, c=partial))
    save(tmp_path / "self/starts.json.gz", dict(starts={"b": {"steps": ["a", "b"]}}, deferred=["a"]))
    assert expected(tmp_path) == dict(starts={}, deferred=["a"])
    save(tmp_path / "self/starts.json.gz", dict(starts={}, deferred=["a", "c"]))
    with pytest.raises(AssertionError):
        expected(tmp_path)
