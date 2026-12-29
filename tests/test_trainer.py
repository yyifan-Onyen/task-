"""Small CPU equivalence checks for the real TRL loss (no downloads)."""

import copy

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from trl import GRPOTrainer

from tgte.trainer import create_trainer


def tiny():
    torch.manual_seed(47)
    core = Tokenizer(
        WordLevel(
            vocab={"<pad>": 0, "<eos>": 1, "<unk>": 2, "look": 3, "take": 4, "find": 5, "a": 6, "b": 7},
            unk_token="<unk>",
        )
    )
    core.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    cfg = Qwen3Config(
        vocab_size=8,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        eos_token_id=1,
        pad_token_id=0,
        bos_token_id=2,
        use_cache=False,
    )
    return Qwen3ForCausalLM(cfg), tok


def examples():
    task = {"id": "game", "env": "alfworld", "limit": 3}
    rows = []
    for i, r in enumerate([0.0, 0.5, 1.0, 1.0]):
        first = dict(
            action="look", ids=[3, 1], state=dict(obs="find a", reward=0.0, done=False, success=False)
        )
        action = dict(
            action="take a" if i < 2 else "take b",
            ids=[4, 6 if i < 2 else 7, 1],
            state=dict(obs="fine", reward=0.0, done=False, success=False),
        )
        end = dict(action="look", ids=[3, 1], state=dict(obs="end", reward=r, done=True, success=r == 1))
        rows.append(
            dict(
                task=task,
                start=1,
                initial=dict(obs="go", done=False, reward=0.0, success=False),
                steps=[first, action, end],
            )
        )
    return rows


def test_mask_loss_and_update(tmp_path):
    model, tok = tiny()
    rows = examples()
    tr = create_trainer(model, tok, [rows[0]["task"]], tmp_path, 0.001, 4, 43, cpu=True)
    data = tr.score(rows)
    rs = torch.tensor([0.0, 0.5, 1.0, 1.0])
    torch.testing.assert_close(data["advantages"], (rs - rs.mean()) / (rs.std() + 1e-4))
    assert data["tool_mask"].sum(1).tolist() == [5] * 4
    assert data["completion_ids"].shape[1] > 5
    assert data["prompt_ids"].shape[1] > 5
    tr.current_gradient_accumulation_steps = 1
    tr.action_mask = data["tool_mask"].bool()
    tr.compute_loss(model, data).backward()
    g = model.lm_head.weight.grad.clone()
    assert g.norm() > 0
    tr.optimizer.zero_grad(set_to_none=True)
    # Compare against a dense head and the package's original implementation.
    tr._get_per_token_logps_and_entropies = GRPOTrainer._get_per_token_logps_and_entropies.__get__(tr)
    tr.compute_loss(model, data).backward()
    torch.testing.assert_close(model.lm_head.weight.grad, g, rtol=1e-4, atol=2e-6)
    del tr._get_per_token_logps_and_entropies
    tr._metrics["train"].clear()
    weights = model.lm_head.weight.detach().clone()
    result = tr.update_online(rows, 300, 0.001)
    assert result["updated"] and result["gradient_norm"] > 0
    assert not torch.equal(model.lm_head.weight, weights)
    assert tr.state.global_step == 1
    flat = copy.deepcopy(rows)
    for row in flat:
        row["steps"][-1]["state"].update(reward=0.0, success=False)
    after = model.lm_head.weight.detach().clone()
    result = tr.update_online(flat, 300, 0.001)
    assert not result["updated"] and torch.equal(model.lm_head.weight, after)


def test_mixed_groups_variable_lengths_flat_omission_matches_trl(tmp_path):
    # Test every parameter, including the Transformer backbone. The reference
    # computes the full dense loss with its structural padding left in place.
    model, tok = tiny()
    a = examples()
    b = copy.deepcopy(a)
    for i, t in enumerate(b):
        t["task"] = dict(t["task"], id="second")
        t["start"] = 0
        t["steps"][0]["ids"] = [3] * (i + 1) + [1]
        t["steps"][1]["state"]["obs"] = " ".join(["a"] * (i + 4))
        if i == 0:
            t["steps"][-1]["ids"] = [4, 5, 6]
    c = copy.deepcopy(a)
    for t in c:
        t["task"] = dict(t["task"], id="flat")
        t["steps"][-1]["state"].update(reward=-1.0, success=False)
    rows = a + b + c
    trainer = create_trainer(
        model, tok, [a[0]["task"], b[0]["task"], c[0]["task"]], tmp_path, 0.001, 12, 43, cpu=True
    )
    data = trainer.score(rows)
    trainer.current_gradient_accumulation_steps = 1
    trainer._get_per_token_logps_and_entropies = GRPOTrainer._get_per_token_logps_and_entropies.__get__(
        trainer
    )
    trainer.compute_loss(model, data).backward()
    gradients = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    assert len(gradients) > 10
    trainer.optimizer.zero_grad(set_to_none=True)
    del trainer._get_per_token_logps_and_entropies
    parts = list(trainer._subsets(data, 110))
    assert len(parts) > 1 and sum(map(len, parts)) == 8
    for idx in parts:
        mini = trainer._trim(data, idx)
        trainer.action_mask = (mini["tool_mask"] * mini["completion_mask"]).bool()
        (trainer.compute_loss(model, mini) * len(idx) / len(rows)).backward()
    for k, p in model.named_parameters():
        if k in gradients:
            torch.testing.assert_close(p.grad, gradients[k], rtol=3e-4, atol=3e-6)


def test_training_checkpoint_roundtrip_with_replay_and_hard_cap(tmp_path, monkeypatch):
    """Run the actual training loop twice on a tiny initialized PEFT Qwen3."""
    import pytest
    from peft import LoraConfig, get_peft_model

    from tgte import audit, metrics, portable, train
    from tgte.exposure import episode_ledger, update_ledger
    from tgte.io import load, save
    from tgte.study import training_config

    def frame(action):
        done = action in ("take", "find")
        return dict(
            obs="a",
            success=action == "take",
            reward=float(action == "take"),
            done=done,
            progress=[int(done)],
        )

    class Env:
        def __init__(self, name):
            self.env = name

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def send(self, cmds):
            return {
                slot: ([frame("start")] if task else []) + [frame(a) for a in actions]
                for slot, task, actions in cmds
            }

    class FixedSampler:
        def __init__(self, model, tok, batch, pages):
            self.device = "cpu"
            self.tok = tok
            self.batch = batch
            self.eos = {1}

        def reset(self):
            pass

        def act(self, slots, pieces, temperature, limit, rng, cap):
            output = {}
            for i in slots:
                ids = [4 + i % 2, 1][:cap]
                cap -= len(ids)
                output[i] = ids
            return output

    def load_model(size, train):
        raw, tok = tiny()
        lora = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
        return get_peft_model(raw, lora), tok

    task = dict(id="item", env="alfworld", limit=5, split="train", family="mini", seed=111)
    history = dict(
        initial=frame("start"),
        task=task,
        start=2,
        steps=[dict(action="look", ids=[3, 1], state=frame("look")) for _ in range(2)],
    )
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "runs"
    p = root / "4b/alfworld/self"
    save(p / "starts.json.gz", dict(starts={"item": history}, deferred=[]))
    for module in (audit, metrics):
        monkeypatch.setattr(module, "RUNS", root)
    for module in (audit, train, portable):
        monkeypatch.setattr(module, "tasks", lambda *args: [task])
    tok = tiny()[1]
    monkeypatch.setattr(audit, "tokenizer", lambda size: tok)
    audit.decode_action.cache_clear()
    monkeypatch.setattr(train, "EnvPool", Env)
    monkeypatch.setattr(train, "Decoder", FixedSampler)
    monkeypatch.setattr(train, "load_policy", load_model)
    monkeypatch.setattr(train, "create_trainer", lambda *args: create_trainer(*args, cpu=True))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "tiny-cpu-test")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    plan = dict(
        envs={"alfworld": dict(budget=43, batch=4, pages=50)},
        policy=dict(lr=0.001, last_fraction=0.30, micro_tokens=300, save_every=2),
    )
    cfg = training_config(plan, "4b", "alfworld", "self", 111)
    out = p / "seed-111"
    old = train.checkpoint

    def interrupted(*args):
        old(*args)
        raise InterruptedError

    monkeypatch.setattr(train, "checkpoint", interrupted)
    with pytest.raises(InterruptedError):
        train.learn(cfg, out)
    assert (out / "latest.pt").is_file() and not (out / "complete.json").exists()
    monkeypatch.setattr(train, "checkpoint", old)
    train.learn(cfg, out)
    stats = audit.audit_run(plan, "4b", "alfworld", "self", 111)
    assert stats["generated"] == 43 and stats["full_group_tokens"] == 40
    assert stats["updates"] == 5 and stats["continued_groups"] == 4
    assert stats["events"] == {"continue": 4, "final": 1, "incomplete": 1}
    summary, curve = metrics.training("4b", "alfworld", "self", 111)
    assert summary["dropped_tokens"] == 3 and sum(r["generated"] for r in curve) == 43
    save(p.parent / "reference/starts.json.gz", dict(starts={}, deferred=[]))
    metrics.csv_file(tmp_path / "train_episodes.csv.gz", episode_ledger(root, [summary]))
    metrics.csv_file(tmp_path / "updates.csv.gz", update_ledger(root, [summary]))
    assert portable.verify_training(tmp_path, {"training": [summary]}, plan) == 24
    altered = dict(summary, signal_tokens=summary["signal_tokens"] - 1)
    with pytest.raises(AssertionError):
        portable.verify_training(tmp_path, {"training": [altered]}, plan)
    train.learn(cfg, tmp_path / "uninterrupted")
    assert load(tmp_path / "uninterrupted/complete.json")["final_adapter"] == stats["final"]
    assert load(out / "complete.json")["initial_adapter"] != stats["final"]
    # Incorrect resume or edited provenance is a hard failure.
    with pytest.raises(RuntimeError):
        train.learn(dict(cfg, lr=0.002), out)
    save(p / "starts.json.gz", dict(starts={}, deferred=[]))
    with pytest.raises(RuntimeError):
        train.learn(cfg, out)
    audit.decode_action.cache_clear()
