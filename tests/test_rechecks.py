"""Fresh evaluations must be matched to the original policy, yet run independently."""

import copy

import pytest

from scripts.compare_repeat import aggregate, discrepancy, main_effect
from scripts.repeat import DEST, entries, repeat_jobs
from scripts.trace import visits
from tgte.io import save
from tgte.study import RUNS, jobs, protocol


def test_repeats_reuse_commands_but_never_write_original_paths():
    primary = {j.name: j for j in jobs(protocol())}
    seen = set()
    for scope, n in [("science", 20), ("main", 60), ("full", 80)]:
        queue = repeat_jobs(scope)
        assert len(queue) == n == len(set(entries(scope)))
        assert len({j.output for j in queue}) == n
        names = {j.name for j in queue}
        assert not seen or seen < names
        seen = names
        for job in queue:
            first = primary[job.name.removeprefix("repeat-")]
            assert job.output == DEST / first.output.relative_to(RUNS)
            assert job.command[:-2] == first.command
            assert job.command[-2:] == ("--out", str(job.output.parent))
            assert first.output in job.requires and first.output != job.output
            assert job.stage in ("test", "extended")


def path():
    return dict(
        task={"id": "sample", "limit": 4},
        start=0,
        initial={"obs": "start"},
        steps=[
            dict(action="look", ids=[1, 2], state=dict(obs="a", reward=0, success=False, done=False)),
            dict(action="right", ids=[8, 2], state=dict(obs="b", reward=1, success=True, done=True)),
        ],
    )


def test_stability_uses_first_cause_but_also_checks_later_outcomes():
    original = path()
    same = copy.deepcopy(original)
    assert discrepancy(original, same)["first_difference"] == "identical"
    changed = copy.deepcopy(original)
    changed["steps"][0]["state"]["obs"] = "other"
    changed["steps"][1].update(action="left", ids=[6, 2])
    changed["steps"][1]["state"].update(success=False, reward=0.1)
    first = discrepancy(original, changed)
    assert first["first_step"] == 1 and first["first_difference"] == "observation"
    summary = aggregate([discrepancy(original, same), first, discrepancy(changed, original)])
    assert summary["success_changed"] == summary["reward_changed"] == summary["actions_changed"] == 2
    assert summary["gained"] == summary["lost"] == summary["identical"] == 1
    assert summary["observation_first"] == 2 and summary["action_first"] == 0
    changed["steps"][0]["state"]["obs"] = "a"
    assert discrepancy(original, changed)["first_difference"] == "action"
    changed["steps"][1]["action"] = "right"
    assert discrepancy(original, changed)["first_difference"] == "tokens"
    changed["initial"]["obs"] = "different"
    with pytest.raises(AssertionError):
        discrepancy(original, changed)


def test_repeat_macro_requires_all_six_main_cells_and_excludes_expanded_population():
    plan = protocol()
    rows = []
    for model in plan["models"]:
        for env in plan["envs"]:
            value = (1 + len(rows)) / 10
            rows.append(
                dict(
                    model=model,
                    env=env,
                    population="main",
                    original_self=value,
                    original_baseline=0.1,
                    original_delta=value - 0.1,
                    repeat_self=value + 0.02,
                    repeat_baseline=0.1,
                    repeat_delta=value - 0.08,
                    change=0.02,
                )
            )
    assert main_effect(rows[:-1], plan) is None
    with pytest.raises(AssertionError):
        main_effect([*rows, rows[0]], plan)
    stats = main_effect([*rows, dict(rows[1], population="full", change=0.5)], plan)
    assert stats["original_delta"] == pytest.approx(0.25)
    assert stats["repeat_delta"] == pytest.approx(0.27)
    assert stats["change"] == pytest.approx(0.02)


def test_native_reissue_counts_original_numbered_menu_and_checks_every_id(tmp_path):
    from tgte.metrics import csv_file
    from tgte.reissues import compact, menu_at, totals, verify_reissues

    original = path()
    original["task"]["env"] = "sciworld"
    original["steps"][0]["state"]["obs"] = "Ambiguous\n0: first\n1: second"
    original["steps"][1]["action"] = "1"
    assert menu_at(original, 1) == (True, True)
    assert menu_at(original, 2) == menu_at(original, 0) == (False, False)
    changed = copy.deepcopy(original)
    changed["steps"][0]["state"]["obs"] = "Ambiguous\n0: second\n1: first"
    changed["steps"][1]["action"] = "0"
    effect = aggregate([discrepancy(original, changed)])
    assert effect["numbered_menu"] == effect["numeric_reply"] == effect["action_changes_after_menu"] == 1
    assert effect["success_changes_after_menu"] == 0
    keys = dict(model="4b", env="sciworld", arm="base", seed=None, part="test")
    record = dict(
        task="sample",
        original_steps=2,
        replay_steps=2,
        first_difference=1,
        fields=["obs"],
        reward_changed=1,
        success_changed=0,
    )
    item = compact(original, record)
    counts = totals([item])
    assert counts["numbered_menu"] == counts["numeric_reply"] == counts["reward_after_number"] == 1
    assert counts["success_after_number"] == 0
    csv_file(tmp_path / "test_episodes.csv.gz", [keys | dict(task_id="sample", actions=2)])
    save(tmp_path / "evaluation_replays.json", dict(summary={"sciworld": counts}, details=[keys | counts]))
    f = tmp_path / "evaluation_replay_episodes.csv.gz"
    csv_file(f, [keys | item])
    assert verify_reissues(tmp_path) == 1
    for edit in [
        dict(task_id="other"),
        dict(first_difference=0),
        dict(reward_changed=0),
        dict(numeric_reply=0),
    ]:
        csv_file(f, [keys | item | edit])
        with pytest.raises((AssertionError, KeyError)):
            verify_reissues(tmp_path)


def test_trace_history_indexes_only_optimized_groups(tmp_path):
    row = path()
    step = dict(
        iteration=40,
        final=False,
        token_start=250,
        groups=[dict(key="sample", start=0, after=0, event="continue", rewards=[1.0] * 4)],
        stats=dict(advantages=[0.0] * 4),
    )
    save(tmp_path / "steps/00040.json", step)
    save(tmp_path / "episodes/00040.json.gz", dict(**step, traces=[row] * 4))
    assert not list(visits(tmp_path, "sample", 2))
    assert not list(visits(tmp_path, "unknown"))
    seen = list(visits(tmp_path, "sample"))
    assert len(seen) == 1
    assert seen[0]["advantages"] == [0] * 4 and seen[0]["trajectories"] == [row] * 4


def test_handoff_signal_and_automatic_final_stage_are_distinct():
    from scripts.handoffs import counts, new_row, update

    seed = ("8b", "alfworld", "self", 4)
    start = dict(depth=1, task_id="a", wins=4, immediate_pairs=0, original_wins=1)
    item = new_row(seed, start)
    untouched = new_row(seed, dict(start, task_id="b"))

    def group(head, after, event, scores):
        return [
            dict(
                task_id="a",
                start=head,
                after=after,
                event=event,
                first_action_class=0,
                reward=v,
                advantage=v - sum(scores) / 4,
                success=int(v == 1),
                complete_group=1,
                final=int(event == "final"),
            )
            for v in scores
        ]

    update(item, group(1, 1, "continue", [1] * 4))
    update(item, group(1, 0, "advance", [1] * 4))
    update(item, group(0, 0, "continue", [0] * 4))
    update(item, group(0, 1, "rollback", [0] * 4))
    update(item, group(0, 0, "final", [1, 0, 1, 1]))
    report = counts([item, untouched])
    assert report["positions"] == 2
    assert report["twice"] == report["only_flat_wins"] == report["advances_to_origin_positions"] == 1
    assert report["signal_at_selected_positions"] == report["signal_anywhere"] == 0
    assert report["origins_after_advance_groups"] == 2 and report["final_origin_groups"] == 1
    assert report["rollbacks_positions"] == 1


def test_partial_reward_can_be_direct_practice_without_a_win():
    from scripts.handoffs import counts, new_row, update

    item = new_row(
        ("4b", "sciworld", "self", 10),
        dict(task_id="boil", depth=5, wins=0, immediate_pairs=1, original_wins=1),
    )
    group = [
        dict(
            task_id="boil",
            start=5,
            after=5,
            event="continue",
            first_action_class=0,
            reward=v,
            advantage=v - 0.1,
            success=0,
            complete_group=1,
            final=0,
        )
        for v in [0.2, 0.1, 0.1, 0.0]
    ]
    update(item, group)
    report = counts([item])
    assert report["signal_at_selected_positions"] == report["signal_anywhere"] == 1
    assert report["flat_win_at_selected_groups"] == report["flat_loss_at_selected_groups"] == 0
    assert report["signal_first_visit_positions"] == 1
    assert report["immediate_first_visit_positions"] == report["immediate_at_selected_groups"] == 0
    group[0]["first_action_class"] = 1
    update(item, group)
    report = counts([item])
    assert report["immediate_first_visit_positions"] == 0
    assert report["immediate_at_selected_positions"] == report["immediate_at_selected_groups"] == 1


def test_access_distinguishes_absence_failure_and_success_at_each_chosen_history():
    from scripts.handoffs import access_summary, baseline_access

    template = dict(
        model="8b",
        env="alfworld",
        arm="baseline",
        seed="9",
        task_id="a",
        start=0,
        final=0,
        complete_group=1,
        self_hit=0,
        reference_hit=0,
        success=1,
    )
    one = dict(template, self_hit=1, success=0)
    last = dict(template, self_hit=1, reference_hit=1, final=1)
    ledger = [template] * 3 + [one] + [last] * 4 + [dict(last, final=0, complete_group=0)] * 4
    ledger += [dict(template, arm="self", self_hit=1, reference_hit=1)] * 4
    ledger += [dict(template, seed="10", self_hit=1)] * 4
    counts = baseline_access(ledger)
    key = ("8b", "alfworld", 9, "a")
    assert access_summary(counts[key], "self") == dict(
        baseline_attempts=4,
        baseline_hits=1,
        baseline_wins=0,
        baseline_access="reached_no_win",
    )
    assert access_summary(counts[key], "reference")["baseline_access"] == "not_reached"
    assert access_summary(counts["8b", "alfworld", 10, "a"], "self")["baseline_access"] == "reached_win"
    assert access_summary(counts["8b", "alfworld", 9, "b"], "self")["baseline_access"] == "unvisited"
