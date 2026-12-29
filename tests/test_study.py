"""Invariants for the frozen jobs, sampler, resume protection and metrics."""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.sample import lock_collection
from tgte.audit import standardized, verify_splits
from tgte.identity import object_hash, sample_identity
from tgte.io import load, save, seed_for
from tgte.policy import CacheCapacity, Decoder
from tgte.rollout import GROUP, ReplayError, Runner, finished, origin, tokens
from tgte.splits import tasks
from tgte.study import jobs, protocol, training_config


def test_protocol_and_jobs():
    p = protocol()
    work = jobs(p)
    assert Counter(j.stage for j in work) == dict(
        initial=6, nominate=6, self=6, reference=6, train=54, test=60, extended=20
    )
    assert len({j.output for j in work}) == len({j.name for j in work}) == len(work)
    assert p["group"] == GROUP == 4
    for env in p["envs"]:
        for size in p["models"]:
            for seed in p["seeds"]:
                cfg = [training_config(p, size, env, arm, seed) for arm in p["arms"]]
                for item in cfg:
                    item.pop("arm")
                assert cfg[0] == cfg[1] == cfg[2]
                for arm in ["self", "reference", "baseline"]:
                    job = next(j for j in work if j.name == f"train-{size}-{env}-{arm}-{seed}")
                    assert not any("test" in f.parts for f in job.requires)
                    if arm != "reference":
                        assert not any(
                            "nominations" in f.parts or "reference" in f.parts for f in job.requires
                        )
                    evaluation = next(j for j in work if j.name == f"test-{size}-{env}-{arm}-{seed}")
                    assert job.output in evaluation.requires
                    assert str(job.output.parent / "adapter") in evaluation.command
                    assert "--temperature" in evaluation.command
                    assert evaluation.command[evaluation.command.index("--temperature") + 1] == "0.0"
    assert all(j.stage == "nominate" or "scripts.nominate" not in j.command for j in work)
    assert all("extended" in j.command for j in work if j.stage == "extended")


def test_partition_coverage():
    main = tasks("sciworld", "test")
    extra = tasks("sciworld", "extended")
    assert len(main) + len(extra) == len({t["id"] for t in main + extra}) == 1819
    for part in ["train", "dev"]:
        assert not {t["id"] for t in main + extra} & {t["id"] for t in tasks("sciworld", part)}
    if Path("data/webshop/goals.json").exists():
        assert verify_splits()["webshop"]["test"] == 500


def test_identity_no_cross_policy_or_cross_split_reuse(tmp_path):
    items = tasks("webshop", "test")[:4]
    identity = sample_identity("webshop", "4b", "test", items, 42, 16, 1, 0.0, "abc")
    lock_collection(tmp_path, identity)
    lock_collection(tmp_path, copy.deepcopy(identity))
    for k, v in [
        ("temperature", 0.5),
        ("adapter", None),
        ("split", "dev"),
        ("size", "8b"),
        ("tasks_sha256", object_hash(items[::-1])),
    ]:
        with pytest.raises(RuntimeError):
            lock_collection(tmp_path, dict(identity, **{k: v}))
    save(tmp_path / "stray/00000.json.gz", items)
    assert load(tmp_path / "stray/00000.json.gz") == items
    with pytest.raises(RuntimeError):
        lock_collection(tmp_path / "stray", identity)
    assert seed_for(1, "8b", 0) == seed_for(1, "8b", 0) != seed_for(1, "4b", 0)


class FakeTokenizer:
    eos_token_id = 9

    def encode(self, text, **kwargs):
        return list(text.encode("utf-8"))

    def decode(self, ids, **kwargs):
        return "take item"


def state(obs, done=False):
    return dict(obs=obs, reward=float(done), done=done, success=done, progress=[int(done)])


class CounterEnv:
    env = "alfworld"

    def __init__(self):
        self.steps = Counter()

    def send(self, cmds):
        out = {}
        for slot, task, commands in cmds:
            frames = []
            if task is not None:
                self.steps[slot] = 0
                frames.append(state("room"))
            for _ in commands:
                self.steps[slot] += 1
                frames.append(state("after action", self.steps[slot] == 2))
            out[slot] = frames
        return out


class SplitDecoder:
    batch = 8
    tok = FakeTokenizer()
    device = "cpu"
    eos = {9}

    def reset(self):
        pass

    def act(self, slots, pieces, temperature, limit, rng, cap):
        if len(slots) > 4:
            raise CacheCapacity()
        out = {}
        for i in slots:
            ids = [1, 2, 9]
            if cap is not None:
                ids = ids[:cap]
                cap -= len(ids)
            out[i] = ids
        return out


def test_hard_cap_partial_last_group_and_rebuilt_context():
    d = SplitDecoder()
    runner = Runner(d, CounterEnv())
    starts = [origin(dict(id=str(i // 4), env="alfworld", limit=3)) for i in range(8)]
    rows = runner.play(starts, 113, token_cap=31)
    assert all(finished(t) for t in rows[:4]) and not any(finished(t) for t in rows[4:])
    assert sum(map(tokens, rows)) == runner.counts["generated"] == 31
    assert runner.counts["batch_splits"] == 1 and runner.counts["new_actions"] == 10
    assert rows[6]["partial"] == [1] and tokens(rows[7]) == 0
    assert all(not t["steps"] and t["initial"] is None for t in starts)


def test_last_survivor_rebuild_preserves_history_rng_and_budget():
    class FinishOthers(CounterEnv):
        def send(self, cmds):
            output = super().send(cmds)
            for i, frames in output.items():
                if i != 3 and self.steps[i]:
                    frames[-1] = state("finished", True)
            return output

    class LastSlot(SplitDecoder):
        resets = 0

        def reset(self):
            self.resets += 1

        def act(self, slots, pieces, temperature, limit, rng, cap):
            if self.resets == 1 and len(slots) == 1:
                self.previous = rng
                self.previous_state = rng.get_state().clone()
                raise CacheCapacity()
            if self.resets == 2:
                assert rng is self.previous and rng.get_state().equal(self.previous_state)
                assert slots == [3] and cap == 3
                self.restored = pieces[0]
            return super().act(slots, pieces, temperature, limit, rng, cap)

    task = dict(id="item", env="alfworld", limit=3)
    runner = Runner(LastSlot(), FinishOthers())
    paths = runner.play([origin(task)] * 4, 17, token_cap=15)
    assert all(map(finished, paths))
    assert runner.decoder.resets == 2 and runner.counts["last_slot_rebuilds"] == 1
    assert runner.counts["resets"] == 4 and runner.counts["new_actions"] == 5
    assert runner.counts["generated"] == sum(map(tokens, paths)) == 15
    assert runner.decoder.restored == runner.chat.live(dict(paths[3], steps=paths[3]["steps"][:1]))


def test_oversized_single_history_still_raises():
    class NoSpace(SplitDecoder):
        def act(self, *args):
            raise CacheCapacity()

    runner = Runner(NoSpace(), CounterEnv())
    with pytest.raises(CacheCapacity):
        runner.play([origin(dict(id="a", env="alfworld", limit=3))], 17)
    assert runner.counts["resets"] == 1 and runner.counts["last_slot_rebuilds"] == 0


def test_failed_replay_accounts_for_whole_batch():
    runner = Runner(SplitDecoder(), CounterEnv())
    item = dict(
        task=dict(id="a", env="alfworld", limit=3),
        initial=state("room"),
        start=1,
        steps=[dict(action="take item", ids=[1, 2, 9], state=state("different"))],
    )
    with pytest.raises(ReplayError) as err:
        runner.play([item] * 4, 137)
    assert err.value.slot == 0
    assert runner.counts["resets"] == runner.counts["replay_actions"] == 4
    assert runner.counts["unstable_restores"] == 1 and runner.counts["generated"] == 0


def test_no_overwriting_zero_position_when_first_sample_is_eos():
    d = object.__new__(Decoder)
    d.batch = 2
    d.lens = [0, 0]
    d.reserve = lambda *args: None
    d.eos = {9}
    seen = []

    def prefill(slots, pieces):
        d.lens = [len(p) for p in pieces]
        return torch.zeros(2, 10)

    def decode(tokens, positions):
        seen.append((tokens.copy(), positions.copy()))
        return torch.zeros(2, 10)

    samples = iter([[9, 3], [2, 4], [1, 9]])
    d.prefill = prefill
    d.decode = decode
    d._sample = lambda *args: torch.tensor(next(samples))
    output = d.act([0, 1], [[1, 2, 3], [1, 2]], 0.9, 8, None)
    assert output == {0: [9], 1: [3, 4, 9]}
    assert seen == [([9, 3], [3, 2]), ([9, 4], [3, 3])]
    assert d.lens == [3, 4]


def test_grpo_normalization_includes_partial_and_negative_scores():
    scores = [0.0, 0.0, 0.0, 0.0, -1.0, 0.11, 0.8, 1.0, 0.5, 0.5, 0.5, 0.5]
    x = torch.tensor(scores).view(-1, 4)
    expected = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 0.0001)
    np.testing.assert_allclose(standardized(scores), expected.flatten().numpy(), atol=2e-6)


def test_deferred_plan_is_disjoint_and_matches_protocol():
    from scripts.deferral import control_jobs, study
    from tgte.study import jobs, protocol

    settings = study()
    extra = control_jobs(settings, True)
    main = jobs(protocol())
    assert len(extra) == 42 and len(control_jobs(settings)) == 36
    assert {q.name for q in extra}.isdisjoint(q.name for q in main)
    assert {q.output for q in extra}.isdisjoint(q.output for q in main)
    assert (
        sum(int(x.command[x.command.index("--budget") + 1]) for x in extra if x.stage == "train") == 8847360
    )
    assert settings["policy"] == protocol()["policy"]
    assert study(1)["seeds"] == protocol()["seeds"][:1]
    assert all("deferred" in str(q.output) for q in extra)
