"""Initial from-scratch episodes or blinded, full-task evaluation."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tgte.envs import EnvPool
from tgte.identity import sample_identity, saved_adapter, state_digest
from tgte.io import batched, load, save, seed_for
from tgte.policy import Decoder, load_policy
from tgte.rollout import GROUP, TEMPERATURE, Runner, finished, origin, reward, success, tokens
from tgte.splits import SEED, tasks


def lock_collection(path, identity):
    path = Path(path)
    path.mkdir(exist_ok=True, parents=True)
    file = path / "manifest.json"
    if file.exists():
        if load(file) != identity:
            raise RuntimeError(f"Different policy, sample or inference settings in {path}")
    elif any(path.glob("*.json.gz")) or (path / "summary.json").exists():
        raise RuntimeError(f"Refusing to reuse unattributed shards in {path}")
    else:
        save(file, identity)


def collect(runner, items, path, group, temp, split, size, seed=SEED, adapter_digest=None):
    rows = []
    path = Path(path)
    identity = sample_identity(
        runner.env.env, size, split, items, seed, runner.decoder.batch, group, temp, adapter_digest
    )
    lock_collection(path, identity)
    t0 = time.monotonic()
    elapsed = 0.0
    calls, env_calls = Counter(), Counter()
    for i, batch in batched(items, runner.decoder.batch // group):
        f = path / f"{i:05}.json.gz"
        perf = path / "costs" / f"{i:05}.json"
        if f.exists() and perf.exists():
            traces = load(f)
            stats = load(perf)
        else:
            start = time.monotonic()
            before = dict(runner.counts)
            env_before = runner.env.stats.copy()
            traces = runner.play(
                [origin(t) for t in batch for _ in range(group)],
                seed_for(seed, split, size, runner.env.env, i),
                temp,
            )
            stats = dict(
                elapsed=time.monotonic() - start,
                counts={k: v - before.get(k, 0) for k, v in runner.counts.items()},
                env={k: v - env_before.get(k, 0) for k, v in runner.env.stats.items()},
            )
            save(perf, stats)
            save(f, traces)
        assert [x["task"] for x in traces] == [t for t in batch for _ in range(group)]
        assert all(finished(t) and t["start"] == 0 for t in traces)
        assert sum(map(tokens, traces)) == stats["counts"]["generated"]
        elapsed += stats["elapsed"]
        calls.update(stats["counts"])
        env_calls.update(stats["env"])
        rows.extend(traces)
        print(
            f"{path} {len(rows)}/{len(items) * group} SR={np.mean(list(map(success, rows))):.4f} "
            f"reward={np.mean(list(map(reward, rows))):.4f} "
            f"gen={calls['generated']} total={time.monotonic() - t0:.1f}s "
            f"env={env_calls['seconds']:.1f}s splits={calls['batch_splits']}",
            flush=True,
        )
    save(
        path / "summary.json",
        dict(
            env=runner.env.env,
            model=size,
            split=split,
            seed=seed,
            group=group,
            temperature=temp,
            tasks=len(items),
            episodes=len(rows),
            successes=sum(map(success, rows)),
            mean_reward=float(np.mean(list(map(reward, rows)))),
            tokens=sum(map(tokens, rows)),
            counts=calls,
            env_stats=env_calls,
            elapsed=elapsed,
            identity=identity,
        ),
    )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["alfworld", "sciworld", "webshop"])
    p.add_argument("size", choices=["4b", "8b"])
    p.add_argument("split", choices=["train", "dev", "test", "extended"])
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--take", type=int)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--temperature", type=float)
    a = p.parse_args()
    torch.manual_seed(SEED)
    group = 1 if a.split in ("test", "extended") else GROUP
    temp = a.temperature if a.temperature is not None else (0.0 if group == 1 else TEMPERATURE)
    if a.batch < group or a.batch % group:
        p.error("Batch must be a positive number of complete groups")
    if a.take is not None and (a.take <= 0 or not a.out):
        p.error("Use --out and a positive --take for partial collections")
    if a.adapter and a.split == "train":
        p.error("Only original policies can collect initial trajectories")
    base_out = Path("runs") / a.size / a.env / a.split
    if a.adapter:
        out = a.out or a.adapter.parent / a.split
        if out.resolve() == base_out.resolve():
            p.error("The adapter evaluation cannot write to the base evaluation path")
        expected = saved_adapter(a.adapter)
        trained = a.adapter.parent / "complete.json"
        if trained.is_file():
            info = load(trained)
            if info["model"] != a.size or info["env"] != a.env or info["final_adapter"] != expected:
                raise RuntimeError("Adapter does not match the recorded training run")
    else:
        out = a.out or base_out
        expected = None
    items = tasks(a.env, a.split)[: a.take]
    lock_collection(
        out, sample_identity(a.env, a.size, a.split, items, SEED, a.batch, group, temp, expected)
    )
    with EnvPool(a.env) as env:
        model, tok = load_policy(a.size, adapter=a.adapter)
        if a.adapter:
            from peft import get_peft_model_state_dict

            if state_digest(get_peft_model_state_dict(model)) != expected:
                raise RuntimeError("The loaded adapter parameters differ from the trained model")
        model.eval()
        d = Decoder(model, tok, batch=a.batch, pages=512 if a.size == "8b" else 660)
        runner = Runner(d, env)
        rows = collect(runner, items, out, group, temp, a.split, a.size, adapter_digest=expected)
        if a.split == "dev":
            for row in rows[::group]:
                print(
                    row["task"]["id"],
                    row["initial"]["obs"][:180],
                    reward(row),
                    [step["action"] for step in row["steps"]],
                    flush=True,
                )


if __name__ == "__main__":
    main()
