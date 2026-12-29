import copy

import pytest

from tgte.curriculum import Schedule, Stage
from tgte.native import canonical_sci
from tgte.rollout import Chat, Runner, origin, prefix, tokens
from tgte.selection import assess, choose, common_depth, menu, nominate, propose
from tgte.splits import tasks


def state(obs, score=0.0, done=False):
    return dict(obs=obs, reward=score, success=score == 1.0 and done, done=done, progress=[5, 14])


def make(actions="abcde", score=0.0, start=0):
    steps = [dict(action=a, state=state("observed " + a), ids=[ord(a), 999]) for a in actions]
    steps[-1]["state"] = state("terminal observation", score, True)
    return dict(
        task=dict(id="task", limit=10, env="alfworld"),
        initial=state("instruction"),
        start=start,
        steps=steps,
    )


def test_branch_counts_and_excludes_decision():
    group = [make("abc", 1), make("abc", 1), make("abd"), make("abz")]
    assert common_depth(group[0], group[-1]) == 2
    [candidate] = propose(group)
    assert candidate["support"] == 4 and candidate["reason"] == "branch"
    assert candidate["depth"] == 2 and candidate["source_idx"] == 0
    assert prefix(group[0], candidate["depth"]) == prefix(group[2], 2)
    assert all(x["depth"] < len(group[x["source_idx"]]["steps"]) for x in menu(group).values())


def test_unequal_observations_and_first_action_fallback():
    a = make("abcde", 1)
    b = make("abcef")
    b["steps"][1]["state"]["obs"] = "unrelated"
    assert common_depth(a, b) == 1
    group = [a, make("fbcde"), make("gxyz"), make("hij")]
    proposed = propose(group)
    assert [c["depth"] for c in proposed] == [2, 3]
    assert all(c["witness"] for c in proposed)
    assert propose([a] * 4) == []
    assert propose([make("a")] * 4) == []
    first = proposed[0]["position"]
    second = proposed[1]["position"]
    assert [x["position"] for x in nominate(group, [second, first])] == [second, first]
    with pytest.raises(ValueError):
        nominate(group, [first])
    with pytest.raises(ValueError):
        nominate(group, [first, first])
    with pytest.raises(KeyError):
        nominate(group, [first, "A99"])


def test_probe_reward_gap_and_failure_only_proof():
    flat = [make("abcde")] * 4
    left, right = propose(flat)
    tr = [make("ab" + a + "nn", r, 2) for a, r in zip("xyxx", [0.0, 0.75, 0.0, 0.0])]
    no_win = assess(left, tr)
    assert not no_win["verified"] and not no_win["useful"]
    choice = choose(flat, [no_win])
    assert choice["selected"] is None and choice["deferred"]
    known = assess(dict(left, witness=True), tr)
    assert known["verified"] and known["immediate_pairs"] == 3
    later = assess(right, [make("abcq" + a, r, 3) for a, r in zip("xyxx", [1.0, 0.0, 1.0, 1.0])])
    assert later["verified"] and later["immediate_pairs"] == 0
    assert choose(flat, [later, known])["selected"] == known
    assert choose(flat, [later])["selected"] == later
    assert not choose([make(score=i / 10) for i in range(4)], [])["deferred"]
    with pytest.raises((AssertionError, ValueError)):
        assess(left, tr[:-1] + [make("fffff", 1.0, 2)])


def test_curriculum_half_rollback_final_and_no_cross_start_updates():
    s = Stage(5)

    def play(r):
        return s.observe([make("abcdefg", x, s.depth) for x in r])

    win = [1.0] * 4
    flat = [0.0] * 4
    assert play(win) == "continue" and s.depth == 5
    assert play(win) == "advance" and s.depth == 2
    assert play(flat) == "continue"
    assert play([0.1, 0.2, 0.3, 0.4]) == "continue" and s.streak_flat_fail == 0
    assert play(flat) == "continue" and play(flat) == "rollback" and s.depth == 5
    for target in [2, 1, 0]:
        assert play(win) == "continue" and play(win) == "advance" and s.depth == target
    assert play(flat) == "continue" and play(flat) == "rollback" and s.depth == 1
    with pytest.raises(ValueError):
        s.observe([make("abcdefg", 1.0, 0)] * 4)
    assert s.observe([make("abcdefg", 1.0, 0)] * 4, final=True) == "final"
    assert s.depth == 0 and s.history == []


def test_schedule_resume_defer_and_fresh_origins():
    items = [dict(id=str(i), limit=10, env="alfworld") for i in range(6)]
    plan = Schedule(items, {}, ["0", "1"], 101)
    assert set(plan.take(4, 0, False)) == {"2", "3", "4", "5"}
    data = copy.deepcopy(plan.dump())
    keys = plan.take(6, 1, False)
    plan.restore(data)
    assert plan.take(6, 1, False) == keys
    assert all(plan.get_start(k) == origin(items[int(k)]) for k in keys)


class Tokenizer:
    eos_token_id = 999

    def encode(self, text, **kw):
        return list(text.encode("utf-8"))


def test_mask_replay_observations_and_no_future_leak():
    a = make("abcde", 1, 2)
    chat = Chat(Tokenizer())
    prompt, completion, mask = chat.train(a)
    assert prompt == chat.live(prefix(a, 2))
    assert [x for x, m in zip(completion, mask) if m] == [99, 999, 100, 999, 101, 999]
    assert sum(mask) == tokens(a)
    b = copy.deepcopy(a)
    b["steps"][0]["state"]["reward"] = 5
    b["steps"][0]["state"]["progress"] = "hidden"
    b["steps"][3]["ids"] = [1, 15, 999]
    b["steps"][4]["state"]["obs"] = "secret"
    assert chat.train(b)[0] == prompt
    # Training uses the exact history at each next decision.
    seq = prompt + completion
    for i in range(2, len(a["steps"])):
        prev = chat.live(prefix(a, i))
        assert seq[: len(prev)] == prev
        assert seq[len(prev) : len(prev) + 2] == a["steps"][i]["ids"]
    assert b"terminal observation" not in bytes(t for t in completion if t < 256)
    assert b"secret" not in bytes(t for t in chat.train(b)[1] if t < 256)


class StubEnv:
    env = "alfworld"

    def __init__(self, trace):
        self.trace = trace
        self.replies = None

    def send(self, requests):
        self.replies = {
            slot: [self.trace["initial"]] + [s["state"] for s in self.trace["steps"][: len(actions)]]
            for slot, _, actions in requests
        }
        return self.replies


def test_validation_rejects_mismatch_completed_exhausted_and_invalid_suffix():
    a = make("abcde", 1)
    stub = StubEnv(a)
    runner = Runner(type("D", (), dict(tok=Tokenizer()))(), stub)
    candidate = dict(source=a, depth=2)
    assert runner.validate([candidate]) == [candidate]
    assert len(stub.replies[0]) == 6
    assert runner.validate([dict(candidate, depth=5)]) == []
    assert runner.validate([dict(candidate, depth=0)]) == []
    for k in ["obs", "progress", "reward"]:
        stub.trace = copy.deepcopy(a)
        stub.trace["steps"][1]["state"][k] = "changed"
        assert runner.validate([candidate]) == []
    stub.trace = copy.deepcopy(a)
    stub.trace["steps"][-1]["state"]["success"] = False
    assert runner.validate([candidate]) == []
    b = make("abcde", 0)
    stub.trace = b
    assert runner.validate([dict(source=b, depth=2)])
    assert len(stub.replies[0]) == 3


def test_science_observation_order_and_menus():
    a = "Room\n\ta jar (containing a seed z, a seed a)\n\ta bee\nExit"
    b = "Room\n\ta bee\n\ta jar (containing a seed a, a seed z)\nExit"
    assert canonical_sci(a) == canonical_sci(b)
    prompt = "Ambiguous request\n0:\tz in garden\n1:\ta in house"
    assert canonical_sci(prompt) == prompt


@pytest.mark.parametrize("name", ["alfworld", "sciworld", "webshop"])
def test_frozen_split(name):
    split = {part: tasks(name, part) for part in ["train", "test", "dev"]}
    for part, rows in split.items():
        assert all(t["split"] == part and t["env"] == name for t in rows)
    ids = [t["id"] for rows in split.values() for t in rows]
    assert len(ids) == len(set(ids))
    if name == "sciworld":
        assert all(len(set(t["family"] for t in rows)) == 30 for rows in split.values())
