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


def test_trial_and_final_kept_separate(tmp_path, monkeypatch):
    from tgte import lete_eval as ev
    from tgte.core import write

    m = dict(
        task=dict(id="1"),
        choices=[dict(ids=[0], edit=["a"]), dict(ids=[1], edit=["b"]), dict(ids=[0, 1], edit=["a", "b"])],
    )
    monkeypatch.setattr(ev, "R", tmp_path)
    monkeypatch.setattr(ev, "data", lambda env: ({"1": m}, dict(test=["1"])))
    assert ev.rule(m, 0, 8) == 2
    assert ev.rule(m, 0, 0) == 1
    assert ev.stage("web", 0) != ev.stage("web", 1) == ev.stage("web", 2)
    for s in ev.SIZES:
        for t in (1, 2, 3):
            hist = ev.history("web", s, t - 1)
            for run in ev.active("web", s, t):
                if run not in ("random", "rule"):
                    write(
                        ev.root("web", s) / f"proposals-{t}" / (run + ".json"), dict(actions={"1": t - 1})
                    )
            keys = ev.trial_keys("web", s, t)
            assert all(("1", j) not in keys for j in range(t - 1))
            for run, js in ev.proposals("web", s, t).items():
                hist[run]["1"].append([js["1"], 2 * t])
            write(ev.root("web", s) / f"history-{t}.json", hist)
    ev.freeze_choices("web")
    a = read(tmp_path / "evaluation/web/locked.json")["8b"]
    assert a["once"]["1"] == a["tau25"]["1"] == 0
    assert a["cross-lete0"]["1"] == a["lete0"]["1"] == 1
    assert a["original"]["1"] is None
    assert len(ev.trial_keys("web", "8b", 0)) >= 3


def test_online_mask_and_order():
    from tgte.lete_value import schedule, spans

    ids = read(R / "split.json")["train"]
    pairs = schedule(123, ids)
    assert len(pairs) == 52 and len(set(sum(pairs, ()))) == 102
    assert pairs == schedule(123, ids)
    steps = [
        dict(context=[1, 2], ids=[3, 4]),
        dict(context=[1, 2, 3, 4, 5], ids=[6]),
        dict(context=[7], ids=[8]),
    ]
    assert list(spans(steps)) == [([1, 2, 3, 4, 5, 6], [1, 2, 4]), ([7, 8], [0])]


def test_online_backprop():
    from types import SimpleNamespace

    from transformers import Qwen3Config, Qwen3ForCausalLM

    from tgte.lete_grpo import GRPO, lora
    from tgte.lete_value import update

    model = lora(
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=32,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                num_hidden_layers=1,
            )
        )
    )
    rows = [
        dict(ok=j == 0, steps=[dict(context=[1, 2], ids=[3 + j, 4], input_tokens=2, output_tokens=2)])
        for j in range(8)
    ]
    stats = update(model, SimpleNamespace(pad_token_id=0), GRPO(model, 1e-4), rows)
    assert stats["grad"] > 0 and stats["reward"] == 0.125 and stats["informative"] == 1


def test_bootstrap_whole_parents():
    from tgte.lete_results import estimate, metrics

    e = estimate([[1, 0], [0, 1]])
    assert e["mean"] == 0.5 and e["sd"] == 0 and e["ci95"] == [0.5, 0.5]
    m = metrics(np.arange(9))
    assert m["moderate"].sum() == 5 and m["partial"].sum() == 7 and m["error"].sum() == 2.5


def test_edit_changes():
    from tgte.lete_results import changed

    m = dict(
        choices=[
            dict(ids=[0], edit=[dict(field="max_cents", value=500)]),
            dict(ids=[1], edit=[dict(field="max_cents", value=600)]),
            dict(ids=[0, 2], edit=[dict(field="max_cents", value=500), dict(field="title", value="plant")]),
        ]
    )
    x = changed(m, 0, 1)
    assert x["relax_price"] and not x["change_fields"] and x["replace"]
    assert changed(m, 0, 2)["add"] and changed(m, 2, 0)["remove"]


def test_published_review_keys_without_merchandise():
    from tgte.lete_review import sample_keys

    for env in ("web", "alf"):
        reviews = read(R / (env + "-review.json"))
        assert Counter(sample_keys(env)) == Counter((r["i"], r["j"]) for r in reviews)
