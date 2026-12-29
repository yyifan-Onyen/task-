"""TRL's group advantage, clipped GRPO loss and optimizer, with online episodes.

We drive optimization one generation batch at a time to stop at a *generated
token* budget. A full trainer step count would favor shorter continuations.
"""

from __future__ import annotations

import time

import torch
from datasets import Dataset
from torch.nn import functional as F
from trl import GRPOConfig, GRPOTrainer

from tgte.rollout import GROUP, TEMPERATURE, Chat, finished, prefix, reward, tokens


def native_reward(completions, environment_return, **kwargs):
    return environment_return


def online_rollout(prompts, trainer):
    # The sampler has just interacted with the native simulators under this
    # policy. TRL receives the exact streamed IDs, not retokenized strings.
    rows = trainer.pending
    trainer.pending = None
    if len(rows) != len(prompts):
        raise ValueError("Mismatched TRL rollout count")
    return dict(
        prompt_ids=[x[0] for x in rows],
        completion_ids=[x[1] for x in rows],
        env_mask=[x[2] for x in rows],
        environment_return=[x[3] for x in rows],
        logprobs=None,
    )


class OnlineGRPO(GRPOTrainer):
    """Retain TRL normalization/loss while avoiding a 152K-way head at observations."""

    def score(self, traces):
        if len(traces) % GROUP or not traces:
            raise ValueError("Expected complete groups")
        chat = Chat(self.processing_class)
        for i in range(0, len(traces), GROUP):
            batch = traces[i : i + GROUP]
            d = batch[0]["start"]
            if not all(
                finished(t) and t["start"] == d and prefix(t, d) == prefix(batch[0], d) for t in batch
            ):
                raise ValueError("Unequal visible histories")
        self.pending = [(*chat.train(t), reward(t)) for t in traces]
        prompts = [dict(prompt=self.processing_class.decode(p)) for p, _, _, _ in self.pending]
        self.model.train()
        data = self._generate_and_score_completions(prompts)
        mask = data["tool_mask"] * data["completion_mask"]
        assert mask.sum(1).tolist() == [tokens(t) for t in traces]
        assert int(data["num_items_in_batch"]) == sum(map(tokens, traces))
        return data

    def _get_per_token_logps_and_entropies(
        self, model, input_ids, attention_mask, logits_to_keep, *args, compute_entropy=False, **kwargs
    ):
        # Only called from the TRL GRPO loss, with beta=0 and num_iterations=1.
        backbone = model.get_base_model() if hasattr(model, "get_base_model") else model
        pos = attention_mask.long().cumsum(1).sub(1).clamp_min(0)
        hidden = backbone.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=pos, use_cache=False
        ).last_hidden_state
        active = self.action_mask
        x = hidden[:, -logits_to_keep - 1 : -1, :][active]
        y = input_ids[:, -logits_to_keep:][active]
        logps, entropy = [], []
        for v, labels in zip(x.split(256), y.split(256), strict=True):
            logits = backbone.lm_head(v).float() / self.temperature
            logps.append(-F.cross_entropy(logits, labels, reduction="none"))
            if compute_entropy:
                with torch.no_grad():
                    entropy.append(torch.logsumexp(logits, dim=-1) - (logits * logits.softmax(-1)).sum(-1))
        empty = torch.zeros(active.shape, device=x.device, dtype=torch.float)
        return (
            empty.masked_scatter(active, torch.cat(logps)),
            empty.masked_scatter(active, torch.cat(entropy)) if compute_entropy else None,
        )

    @staticmethod
    def _subsets(data, micro_tokens, max_actions=1100):
        """Trim structural padding. Flat groups have exactly zero derivative.

        The outer loop still normalizes by the full generation batch, including
        any zero-advantage trajectories omitted from the expensive forward.
        """
        p = data["prompt_mask"].sum(1).tolist()
        c = data["completion_mask"].sum(1).tolist()
        a = (data["tool_mask"] * data["completion_mask"]).sum(1).tolist()
        active = [i for i, v in enumerate(data["advantages"].tolist()) if v != 0]
        active.sort(key=lambda i: (p[i] // 256, c[i]))
        batch = []
        for i in active:
            proposed = batch + [i]
            padded = (max(p[j] for j in proposed) + max(c[j] for j in proposed)) * len(proposed)
            if batch and (padded > micro_tokens or sum(a[j] for j in proposed) > max_actions):
                yield batch
                batch = []
            batch.append(i)
        if batch:
            yield batch

    @staticmethod
    def _trim(data, indices):
        p = int(data["prompt_mask"][indices].sum(1).max())
        c = int(data["completion_mask"][indices].sum(1).max())
        return {
            key: (
                value[indices, -p:]
                if key.startswith("prompt")
                else value[indices, :c]
                if value.ndim == 2
                else value[indices]
                if value.ndim == 1
                else value
            )
            for key, value in data.items()
        }

    def update_online(self, traces, micro_tokens, lr):
        t0 = time.monotonic()
        data = self.score(traces)
        self.current_gradient_accumulation_steps = 1
        self.optimizer.zero_grad(set_to_none=True)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        advantages = data["advantages"].detach().tolist()
        batches = list(self._subsets(data, micro_tokens))
        metrics = dict(
            advantages=advantages,
            nonzero=sum(v != 0 for v in advantages),
            active_groups=int(data["advantages"].view(-1, GROUP).ne(0).any(1).sum()),
            masked_actions=int(data["num_items_in_batch"]),
            signal_tokens=sum(tokens(t) for t, v in zip(traces, advantages, strict=True) if v != 0),
            prompt_tokens=data["prompt_mask"].sum(1).tolist(),
            observation_tokens=(data["completion_mask"] * data["tool_mask"].eq(0)).sum(1).tolist(),
            microbatches=len(batches),
            gradient_norm=0.0,
            loss=0.0,
            updated=False,
            lr=lr,
        )
        for indices in batches:
            mini = self._trim(data, indices)
            self.action_mask = (mini["tool_mask"] * mini["completion_mask"]).bool()
            loss = self.compute_loss(self.model, mini) * (len(indices) / len(traces))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite TRL loss")
            self.accelerator.backward(loss)
            metrics["loss"] += float(loss.detach())
        if batches:
            norm = torch.nn.utils.clip_grad_norm_(
                (p for p in self.model.parameters() if p.requires_grad),
                self.args.max_grad_norm,
                error_if_nonfinite=True,
            )
            metrics["gradient_norm"] = float(norm)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.state.global_step += 1
            metrics["updated"] = True
        self.model.eval()
        self.action_mask = None
        metrics["entropy"] = sum(self._metrics["train"]["entropy"]) / max(1, len(batches))
        self._metrics["train"].clear()
        metrics["update_seconds"] = time.monotonic() - t0
        return metrics


def create_trainer(model, tok, items, directory, lr, batch, seed, cpu=False):
    cfg = GRPOConfig(
        output_dir=str(directory),
        seed=seed,
        data_seed=seed,
        report_to="none",
        use_cpu=cpu,
        bf16=not cpu,
        fp16=False,
        gradient_checkpointing=not cpu,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=lr,
        optim="adamw_torch" if cpu else "adamw_torch_fused",
        adam_beta1=0.9,
        adam_beta2=0.999,
        weight_decay=0.0,
        max_grad_norm=1.0,
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=1,
        num_generations=GROUP,
        num_iterations=1,
        beta=0.0,
        epsilon=0.2,
        temperature=TEMPERATURE,
        scale_rewards="group",
        loss_type="grpo",
        max_completion_length=32768,
        mask_truncated_completions=False,
        use_vllm=False,
        save_strategy="no",
        disable_tqdm=True,
        remove_unused_columns=False,
    )
    dataset = Dataset.from_list([dict(prompt=t["id"]) for t in items])
    trainer = OnlineGRPO(
        model=model,
        args=cfg,
        train_dataset=dataset,
        processing_class=tok,
        reward_funcs=native_reward,
        rollout_func=online_rollout,
    )
    if trainer.accelerator.num_processes != 1:
        raise ValueError("Run each independent arm in one process on its own GPU")
    if not cpu:
        trainer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer.create_optimizer()
    return trainer
