from collections import Counter

import numpy as np
import pytest

from tgte.core import read
from tgte.lete_editor import best, reward
from tgte.lete_grpo import runs
from tgte.lete_pool import R
from tgte.lete_table import pair_features, summarize


def test_pinned_design():
    configs = list(runs())
    assert len({(c["env"], c["size"], c["run"]) for c in configs}) == 38
    assert Counter(c["env"] for c in configs) == dict(web=22, alf=4, solver=12)
    assert configs == read(R / "manifest.json")
    split = read(R / "split.json")
    assert [len(split[p]) for p in ("train", "dev", "test")] == [102, 47, 60]
    assert len(set(sum(split.values(), []))) == 209


def test_reward():
    scores = [0, 2, 4, 6, 8]
    for tau in (0.25, 0.5, 0.75):
        assert reward(scores, -1, [], tau) == reward(scores, 5, [], tau) == 0
        j = int(4 * tau)
        assert reward(scores, j, [], tau) == 1 and reward(scores, j, [j], tau) == 0
    assert [reward(scores, j, [], 0.5) for j in range(5)] == [0, 0.5, 1, 0.5, 0]
    assert best([(2, 3), (1, 5)], 0.5) == 2
    assert best([(2, 8), (1, 2)], 0.25) == 1


def test_pairs_hide_target_and_equal_group_counts():
    m = dict(menu=["x", "y"], choices=[dict(ids=idx, simple=[1] * 9) for idx in ([0], [1], [0, 1])])
    x, y, d = pair_features(m, [8, 4, 0])
    x2, y2, _ = pair_features(m, [8, 4, 7])
    assert len(y) == 6 and y[1] == 0 and y2[1] == 7 / 8
    assert np.array_equal(x[:, :d], x2[:, :d])
    assert np.array_equal(x[:4], x2[:4])
    a = summarize(dict(a=[0, 1, 7, 8], b=[2, 3, 6]), ["a", "b"])
    assert a["empty"] == 1 and a["moderate"] == 3


def test_verl_signal():
    import torch

    from tgte.lete_grpo import GRPO

    m = torch.nn.Linear(1, 1, bias=False)
    m.weight.data.zero_()
    trainer = GRPO(m, 1e-4)
    adv = trainer.advantage(torch.tensor([0.0, 1.0] * 4 + [1.0] * 8))
    assert adv[0] < 0 and adv[1] > 0 and torch.all(adv[8:] == 0)
    x = torch.tensor([[-1.0], [1.0]] * 8)
    loss = trainer.loss(torch.nn.functional.logsigmoid(m(x)), adv[:, None])
    loss.backward()
    assert trainer.step() > 0 and m.weight.item() == pytest.approx(0.0001)
