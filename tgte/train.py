"""One independent base/selector condition, to a hard generation budget."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import torch
import trl
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from scripts.download import MODELS
from tgte.curriculum import Schedule, Stage
from tgte.envs import EnvPool
from tgte.identity import file_hash, object_hash, saved_adapter, state_digest
from tgte.io import load, save, seed_for
from tgte.policy import Decoder, load_policy
from tgte.rollout import GROUP, TEMPERATURE, ReplayError, Runner, finished, reward, success, tokens
from tgte.splits import SEED, tasks
from tgte.trainer import create_trainer


def learning_rate(base, progress):
    if progress < 0.05:
        return base * (0.1 + 0.9 * progress / 0.05)
    return base * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * (progress - 0.05) / 0.95)))


def digest_adapter(model):
    return state_digest(get_peft_model_state_dict(model))


def checkpoint(path, trainer, schedule, progress, counts):
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            adapter=get_peft_model_state_dict(trainer.model),
            optimizer=trainer.optimizer.state_dict(),
            schedule=schedule.dump(),
            progress=progress,
            counts=dict(counts),
        ),
        tmp,
    )
    os.replace(tmp, path)


def learn(config, out, resume=True):
    torch.manual_seed(config["seed"])
    size, name, arm = config["model"], config["env"], config["arm"]
    batch, budget = config["batch"], config["budget"]
    if batch % GROUP or batch < GROUP or budget <= 0:
        raise ValueError("Batch must contain whole groups and budget must be positive")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    checkpoint_path = out / "latest.pt"
    if (out / "config.json").exists() and load(out / "config.json") != config:
        raise RuntimeError(f"Configuration changed for {out}; choose a new directory")
    save(out / "config.json", config)
    items = tasks(name, "train")
    identity = dict(
        model=list(MODELS[size]),
        train_sha256=object_hash(items),
        group=GROUP,
        temperature=TEMPERATURE,
        trl=trl.__version__,
        starts_sha256=None,
    )
    if arm == "baseline":
        starts, deferred = {}, []
    else:
        source_path = Path("runs") / size / name / arm / "starts.json.gz"
        identity["starts_sha256"] = file_hash(source_path)
        source = load(source_path)
        starts, deferred = source["starts"], source["deferred"]
        assert all(
            t["task"]["split"] == "train" and t["task"]["id"] == k and t["start"] == len(t["steps"])
            for k, t in starts.items()
        )
        assert all(t["task"] in items and t["start"] > 0 for t in starts.values())
        assert set(deferred).isdisjoint(starts) and set(deferred) <= {t["id"] for t in items}
    if (out / "identity.json").exists() and load(out / "identity.json") != identity:
        raise RuntimeError(f"Training inputs changed for {out}")
    save(out / "identity.json", identity)
    if (out / "complete.json").exists():
        if saved_adapter(out / "adapter") != load(out / "complete.json")["final_adapter"]:
            raise RuntimeError(f"Weights changed after {out} was marked complete")
        print(f"{out} complete")
        return
    schedule = Schedule(items, starts, deferred, config["seed"])
    progress = dict(
        iteration=0,
        updates=0,
        generated=0,
        full_group_tokens=0,
        groups=0,
        active_groups=0,
        continued_groups=0,
        final_groups=0,
        elapsed=0.0,
        avg_cost=0.0,
        events={},
    )
    with EnvPool(name) as env:
        model, tok = load_policy(size, train=True)
        trainer = create_trainer(model, tok, items, out, config["lr"], batch, config["seed"])
        model = trainer.model
        trainable = [k for k, p in model.named_parameters() if p.requires_grad]
        if not trainable or not all("lora_" in k for k in trainable):
            raise RuntimeError("Expected only trainable LoRA matrices")
        initial = digest_adapter(model)
        counts = {}
        if checkpoint_path.exists():
            if not resume:
                raise RuntimeError(f"Checkpoint exists at {out}")
            stored = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            result = set_peft_model_state_dict(model, stored["adapter"])
            assert not result.unexpected_keys
            trainer.optimizer.load_state_dict(stored["optimizer"])
            schedule.restore(stored["schedule"])
            progress, counts = stored["progress"], stored["counts"]
            trainer.state.global_step = progress["updates"]
            del stored
            print("Resuming", progress, flush=True)
        print(f"{out} PID={os.getpid()} TRL {trl.__version__}, initial adapter {initial}", flush=True)
        model.eval()
        d = Decoder(model, tok, batch=batch, pages=config["pages"])
        runner = Runner(d, env)
        runner.counts.update(counts)
        while progress["generated"] < budget:
            started = time.monotonic()
            current = progress["generated"]
            remaining = budget - current
            iteration = progress["iteration"]
            final = current >= budget * (1 - config["last_fraction"])
            n = min(batch // GROUP, max(1, int(remaining / max(1, 1.35 * progress["avg_cost"]))))
            keys = schedule.take(n, progress["updates"], final)
            seed = seed_for(config["seed"], size, name, "update", iteration)
            initial_counts = runner.counts.copy()
            events = Counter()
            discarded = []
            while True:
                origins = [schedule.get_start(k) for k in keys]
                try:
                    rows = runner.play(
                        [t for t in origins for _ in range(GROUP)], seed, TEMPERATURE, remaining
                    )
                    break
                except ReplayError as exc:
                    key = keys[exc.slot // GROUP]
                    if origins[exc.slot // GROUP]["start"] == 0:
                        raise
                    # A prefix can become invalid after moving earlier. Discard
                    # this curriculum entry instead of training on a new state.
                    print(f"Discarded unstable prefix for {key}", flush=True)
                    discarded.append(key)
                    schedule.state[key] = Stage(visits=schedule.state[key].visits)
                    events["invalid_replay"] += 1
            sampled = time.monotonic() - started
            used = sum(map(tokens, rows))
            if used <= 0 or used > remaining:
                raise RuntimeError(f"Incorrect token accounting {used}/{remaining}")
            train_rows = []
            records = []
            for j, k in enumerate(keys):
                group = rows[j * GROUP : (j + 1) * GROUP]
                if not all(map(finished, group)):
                    assert used == remaining
                    events["incomplete"] += 1
                    continue
                train_rows.extend(group)
                s = schedule.state[k]
                old = group[0]["start"]
                event = s.observe(group, final)
                events[event] += 1
                records.append(
                    dict(
                        key=k,
                        start=old,
                        after=s.depth,
                        event=event,
                        rewards=list(map(reward, group)),
                        wins=sum(map(success, group)),
                    )
                )
            if train_rows:
                lr = learning_rate(config["lr"], (current + used * 0.5) / budget)
                stats = trainer.update_online(train_rows, config["micro_tokens"], lr)
            else:
                stats = dict(
                    active_groups=0,
                    updated=False,
                    gradient_norm=0.0,
                    entropy=0.0,
                    update_seconds=0.0,
                    advantages=[],
                    masked_actions=0,
                )
            progress["iteration"] += 1
            progress["generated"] += used
            progress["full_group_tokens"] += stats["masked_actions"]
            progress["updates"] += int(stats["updated"])
            progress["groups"] += len(records)
            progress["active_groups"] += stats["active_groups"]
            progress["continued_groups"] += sum(r["start"] > 0 for r in records)
            progress["final_groups"] += len(records) * int(final)
            progress["avg_cost"] = progress["full_group_tokens"] / max(progress["groups"], 1)
            progress["events"] = dict(Counter(progress["events"]) + events)
            progress["elapsed"] += time.monotonic() - started
            step = dict(
                iteration=iteration,
                policy_seed=seed,
                token_start=current,
                token_end=current + used,
                final=final,
                groups=records,
                stats=stats,
                events=events,
                discarded=discarded,
                rollout_seconds=sampled,
                counts={k: v - initial_counts.get(k, 0) for k, v in runner.counts.items()},
            )
            save(out / "episodes" / f"{iteration:05}.json.gz", dict(traces=rows, **step))
            save(out / "steps" / f"{iteration:05}.json", step)
            print(
                f"{out} batch={iteration} t={progress['generated']}/{budget} "
                f"signal={stats['active_groups']}/{len(records)} steps={progress['updates']} "
                f"grad={stats['gradient_norm']:.4f} H={stats['entropy']:.3f} "
                f"sample={sampled:.2f} update={stats['update_seconds']:.2f} "
                f"peak={torch.cuda.max_memory_allocated() / 1e9:.2f}GB "
                f"elapsed={progress['elapsed']:.1f} events={dict(events)}",
                flush=True,
            )
            if progress["iteration"] % config["save_every"] == 0 or progress["generated"] == budget:
                checkpoint(checkpoint_path, trainer, schedule, progress, runner.counts)
                save(out / "status.json", progress)
        assert trainer.state.global_step == progress["updates"]
        if not progress["updates"]:
            raise RuntimeError("No informative groups observed")
        final_hash = digest_adapter(model)
        if initial == final_hash:
            raise RuntimeError("Weights did not change")
        model.save_pretrained(out / "adapter", safe_serialization=True)
        assert saved_adapter(out / "adapter") == final_hash
        summary = dict(
            **config,
            **progress,
            counts=dict(runner.counts),
            trl=trl.__version__,
            initial_adapter=initial,
            final_adapter=final_hash,
            identity=identity,
            gpu=torch.cuda.get_device_name(),
            trained_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        )
        save(out / "complete.json", summary)
        print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["alfworld", "sciworld", "webshop"])
    p.add_argument("model", choices=["4b", "8b"])
    p.add_argument("arm", choices=["baseline", "self", "reference"])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--pages", type=int, default=300)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--last-fraction", type=float, default=0.20)
    p.add_argument("--micro-tokens", type=int, default=6144)
    p.add_argument("--save-every", type=int, default=10)
    args = p.parse_args()
    out = args.out or Path("runs") / args.model / args.env / args.arm / f"seed-{args.seed}"
    config = vars(args)
    config.pop("out")
    learn(config, out)


if __name__ == "__main__":
    main()
