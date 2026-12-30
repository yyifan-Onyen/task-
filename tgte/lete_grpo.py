"""Single-device on-policy driver using verl's GRPO, actor loss and optimizer."""

import fcntl
import hashlib
import os
import time
from contextlib import contextmanager

import numpy as np
import torch

from tgte.core import digest, read, write
from tgte.lete_pool import SIZES, R, W
from tgte.solve import model_info

SEEDS = (20261228, 20261229, 20261230)


def runs():
    for s in SIZES:
        for i, seed in enumerate(SEEDS):
            for method in ("lete", "blind"):
                yield dict(
                    env="web",
                    size=s,
                    run=f"{method}{i}",
                    seed=seed,
                    feedback=method == "lete",
                    tau=0.5,
                    tries=2,
                    n=102,
                )
            if i == 0:
                for method in ("lete", "blind"):
                    yield dict(
                        env="alf",
                        size=s,
                        run=f"{method}0",
                        seed=seed,
                        feedback=method == "lete",
                        tau=0.5,
                        tries=2,
                        n=48,
                    )
            for cond in ("original", "mix"):
                yield dict(env="solver", size=s, run=f"{cond}{i}", seed=seed, mix=cond == "mix")
        for run, tau, tries, n in [
            ("three", 0.5, 3, 102),
            ("tau25", 0.25, 2, 102),
            ("tau75", 0.75, 2, 102),
            ("n25", 0.5, 2, 25),
            ("n50", 0.5, 2, 50),
        ]:
            yield dict(env="web", size=s, run=run, seed=SEEDS[0], feedback=True, tau=tau, tries=tries, n=n)


def config(env, size, run):
    return next(c for c in runs() if (c["env"], c["size"], c["run"]) == (env, size, run))


def paths(c):
    key = f"{c['env']}/{c['size']}/{c['run']}"
    return W / "models" / key, R / "training" / (key + ".json")


def adapter_id(path):
    return hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def load_base(size):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    info = model_info(size)
    tok = AutoTokenizer.from_pretrained(info["path"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        info["path"], dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    return model, tok


def lora(base):
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            lora_dropout=0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(params) == 8 * model.config.num_hidden_layers and all("lora_" in n for n in params)
    model.config.use_cache = False
    return model


class GRPO:
    def __init__(self, model, lr):
        import verl
        from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, compute_policy_loss_vanilla
        from verl.workers.config.actor import ActorConfig
        from verl.workers.config.optimizer import FSDPOptimizerConfig, build_optimizer

        assert verl.__version__ == "0.8.0"
        self.adv_fn = compute_grpo_outcome_advantage
        self.loss_fn = compute_policy_loss_vanilla
        self.actor = ActorConfig(strategy="fsdp", rollout_n=8, ppo_micro_batch_size_per_gpu=1)
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = build_optimizer(self.params, FSDPOptimizerConfig(lr=lr, weight_decay=0.0))

    def advantage(self, rewards):
        r = rewards.reshape(-1, 1)
        assert r.numel() % 8 == 0
        adv, _ = self.adv_fn(r, torch.ones_like(r), np.arange(r.numel() // 8).repeat(8))
        return adv.view_as(rewards)

    def loss(self, logp, adv, mask=None):
        # One update per on-policy batch. The pre-update log probabilities are exact at this point.
        if mask is None:
            mask = torch.ones_like(logp)
        loss, _ = self.loss_fn(
            old_log_prob=logp.detach(), log_prob=logp, advantages=adv, response_mask=mask, config=self.actor
        )
        return loss

    def step(self):
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return norm.item()


def train(c, engine):
    from transformers import set_seed

    folder, target = paths(c)
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder / "training") as acquired:
        if not acquired:
            return
        if target.exists():
            assert read(target)["adapter_sha256"] == adapter_id(folder / "adapter")
            return
        set_seed(c["seed"])
        model, tok = load_base(c["size"])
        set_seed(c["seed"])
        model = lora(model)
        lr = 1e-5 if c["env"] == "solver" else 5e-5
        trainer = GRPO(model, lr)
        start = time.monotonic()
        curve = []
        for row in engine(c, model, tok, trainer):
            curve.append(row)
            write(folder / "curve.json", curve)
            print(
                folder,
                len(curve),
                row["reward"],
                row["grad"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
        assert len(curve) == (52 if c["env"] == "solver" else 64)
        model.save_pretrained(folder / "adapter", save_embedding_layers=False)
        assert any(row["grad"] > 0 for row in curve), "No update signal in this run"
        write(
            target,
            dict(
                config=c,
                verl="0.8.0",
                rank=16,
                base=model_info(c["size"])["revision"],
                lr=lr,
                trainable=sum(p.numel() for p in trainer.params),
                curve=curve,
                curve_sha256=digest(curve),
                gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                seconds=time.monotonic() - start,
                adapter_sha256=adapter_id(folder / "adapter"),
            ),
        )


if __name__ == "__main__":
    write(R / "manifest.json", list(runs()))
