from copy import deepcopy

from tgte.exposure import encountered, summarize_encounters, unpack_batch
from tgte.rollout import prefix


def example():
    return dict(
        initial={"obs": "start"},
        task={"id": "test-item", "env": "alfworld", "limit": 4},
        start=0,
        steps=[
            dict(action="go", ids=[1, 2], state=dict(obs="A", done=False, reward=0, success=False)),
            dict(
                action="take pear",
                ids=[3, 4],
                state=dict(obs="You pick up a pear", done=False, reward=0, success=False),
            ),
            dict(action="clean pear", ids=[5], state=dict(obs="C", done=True, reward=1, success=True)),
        ],
    )


def test_encounter_matches_observations_and_requires_a_new_decision():
    row = example()
    target = prefix(row, 2)
    assert encountered(row, target)
    assert encountered(dict(row, start=1), target)
    assert encountered(dict(row, start=2), target)
    assert not encountered(dict(row, start=3), target)
    assert not encountered(dict(row, initial={"obs": "unseen"}), target)
    assert not encountered(dict(row, steps=row["steps"][:2]), target)
    assert not encountered(row, None)
    mismatch = deepcopy(row)
    mismatch["steps"][1]["state"]["obs"] = "D"
    assert not encountered(mismatch, target)
    mismatch = deepcopy(row)
    mismatch["steps"][0]["action"] = "look"
    assert not encountered(mismatch, target)
    mismatch = deepcopy(row)
    mismatch["steps"][2]["action"] = "put pear"
    assert encountered(mismatch, target)


def test_portable_training_rows_count_capped_tokens_and_exclude_residual_groups():
    t = example()
    k = t["task"]["id"]
    batch = dict(
        iteration=2,
        final=False,
        groups=[dict(key=k, start=0, rewards=[1] * 4, after=0, event="continue")],
        traces=[t] * 4,
        stats=dict(advantages=[0.0] * 4, prompt_tokens=[5] * 4, observation_tokens=[6] * 4),
    )
    selectors = {"self": {k: prefix(t, 2)}, "reference": {}}
    raw = list(unpack_batch(batch, {}, selectors))
    assert all(r["opportunity"] and r["self_hit"] and not r["reference_hit"] for r in raw)
    assert all(r["first_action_class"] == 0 for r in raw)
    short = dict(t, steps=t["steps"][:2], partial=[42])
    batch.update(iteration=3, final=True, traces=[t] * 3 + [short], groups=[])
    tail = list(unpack_batch(batch, {}, selectors))
    assert tail[3]["generated"] == 5 and tail[3]["success"] is None
    assert not any(t["self_hit"] or t["opportunity"] for t in tail)
    assert not any(t["complete_group"] for t in tail)
    assert all(t["first_action_class"] is None for t in tail)
    cell = {"self": {"all": {k}}, "reference": {"all": set()}}
    result = list(summarize_encounters(("4b", "alfworld", "self", 3), raw + tail, cell))
    assert len(result) == 6
    assert result[0]["generated"] == 40
    assert result[0]["visits"] == result[0]["encounters"] == 4
    assert result[0]["with_signal"] == result[1]["encounters"] == 0
    assert result[0]["wins"] == 4
    assert result[0]["encounters_per_100k"] == 10000
    assert result[-2]["phase"] == "final" and result[-2]["visits"] == 0


def test_command_classes_start_after_replay_and_reset_each_group():
    first = example()
    key = first["task"]["id"]
    first["start"] = 2
    traces = []
    for action in ["A", "A", "B", "A", "B", "C", "A", "A"]:
        t = deepcopy(first)
        t["steps"][2]["action"] = action
        traces.append(t)
    batch = dict(
        iteration=2,
        final=False,
        groups=[dict(key=key, start=2, rewards=[1] * 4, after=2, event="continue")] * 2,
        traces=traces,
        stats=dict(advantages=[0.0] * 8, prompt_tokens=[5] * 8, observation_tokens=[6] * 8),
    )
    selectors = {"self": {key: prefix(first, 2)}, "reference": {}}
    out = list(unpack_batch(batch, {}, selectors))
    assert [r["first_action_class"] for r in out] == [0, 0, 1, 0, 0, 1, 2, 2]
