"""Regression checks for the post hoc ALFWorld observation analysis."""

import pytest

from scripts.alf_outcomes import classify, confirmations, discordant, summarize

HEAT = "valid_unseen/pick_heat_then_place_in_recep-Apple-None-Table-1/trial/game.tw-pddl"
LIGHT = "valid_unseen/look_at_obj_in_light-Mug-None-DeskLamp-1/trial/game.tw-pddl"
APPLE = "You pick up the apple 3 from the fridge 1."
MUG = "You pick up the mug 2 from the desk 1."
MICROWAVE = "You heat the apple 3 using the microwave 1."


def test_target_requires_environment_acknowledgment_and_correct_instance():
    trace = dict(
        steps=[
            dict(action="take apple 3 from fridge 1", state=dict(obs="Nothing happens.")),
            dict(action="take mug 2 from desk 1", state=dict(obs=MUG)),
            dict(action="take apple 3 from fridge 1", state=dict(obs=APPLE)),
            dict(
                action="clean apple 3 with sinkbasin 1",
                state=dict(obs="You clean the apple 3 using the sinkbasin 1."),
            ),
            dict(action="heat apple 3 with microwave 1", state=dict(obs=MICROWAVE)),
        ]
    )
    observed = confirmations(trace)
    assert len(observed) == 4 and observed[0] == [2, MUG]
    assert classify(HEAT, 2, 0, observed[:1])["outcome"] == "no_pickup"
    assert classify(HEAT, 4, 0, observed[:3])["outcome"] == "no_tool"
    end = classify(HEAT, 5, 0, observed)
    assert (end["outcome"], end["first_pickup"], end["first_tool_use"]) == ("after_tool", 3, 5)
    assert classify(HEAT, 6, 1, observed)["outcome"] == "success"
    with pytest.raises(AssertionError):
        classify(HEAT, 6, 1, observed[:3])
    with pytest.raises(AssertionError):
        classify(HEAT, 6, 0, [[1, APPLE.replace("3", "4")], [3, MICROWAVE]])


def test_pickup_can_be_the_terminal_action():
    end = classify(LIGHT, 2, 1, [[2, MUG]])
    assert end["first_pickup"] == 2 and not end["first_tool_use"] and end["outcome"] == "success"
    assert classify(LIGHT, 3, 0, [[2, MUG]])["outcome"] == "other_incomplete"


def test_alf_failure_partition_pairs_within_seed():
    outcomes = [("1", "success", "no_tool"), ("2", "no_pickup", "success"), ("3", "no_tool", "after_tool")]
    data = [
        dict(model="4b", arm=a, seed=seed, task_id=HEAT, operation="heat", outcome=value)
        for seed, baseline, own in outcomes
        for a, value in [("baseline", baseline), ("self", own)]
    ]
    summary = list(summarize(data))
    assert len(summary) == 4 and all(s["n"] == 3 and s["success"] == 1 for s in summary)
    by_winner = {r["winner"]: r for r in discordant(data) if r["model"] == "4b"}
    assert by_winner["baseline"]["no_tool"] == by_winner["baseline"]["n"] == 1
    assert by_winner["self"]["no_pickup"] == by_winner["self"]["n"] == 1
