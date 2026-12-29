"""Reproduce the WebShop cache edge case from its saved, pre-batch LoRA.

The reference run uses a larger page pool. Both runs resample with the
original GPU generator, from the original tasks, in new native environments.
Neither updates any model or writes to the training directory.
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

from tgte.exposure import table
from tgte.identity import file_hash, object_hash
from tgte.io import load, save, seed_for
from tgte.rollout import GROUP, TEMPERATURE, Runner, origin, tokens
from tgte.study import RUNS, protocol, training_config

CASE = "4b", "webshop", "baseline", 20261228
BATCH = 18
PREFIX = RUNS / "checks/hotfix/first"
WORK = RUNS / "4b/webshop/baseline/seed-20261228"


def run_once(model, tokenizer, config, batch, pages, *, force=False):
    import torch

    from tgte.envs import EnvPool
    from tgte.policy import PAGE, CacheCapacity, Decoder

    class Monitor(Decoder):
        def act(self, slots, pieces, temperature, max_tokens, generator, token_cap):
            if force:
                # The preceding training batch has one survivor after turn five.
                # Fix its logged commands so that 173 pages exercise the branch
                # independently of numerical variation in the sampled batch.
                expected = {i: batch["traces"][i]["steps"][self.turns[i]]["ids"] for i in slots}

                def teacher(logits, temperature, generator):
                    k = teacher.step
                    teacher.step += 1
                    issued = [0] * len(logits)
                    for j, i in enumerate(slots):
                        if k < len(expected[i]):
                            issued[j if k == 0 else i] = expected[i][k]
                    return torch.tensor(issued, dtype=torch.long, device=logits.device)

                teacher.step = 0
                self._sample = teacher
            try:
                output = super().act(slots, pieces, temperature, max_tokens, generator, token_cap)
            except CacheCapacity:
                if len(slots) == 1:
                    i = slots[0]
                    before = self.lens[i] + len(pieces[0])
                    required = (before + max_tokens + PAGE - 1) // PAGE
                    idle = sum(len(b) for j, b in enumerate(self.blocks) if i != j)
                    self.overflow.append(
                        dict(
                            active_slot=i,
                            idle_pages=idle,
                            active_pages=required,
                            prompt_length=before,
                            new_tokens_before_rebuild=self.generated,
                        )
                    )
                raise
            if force:
                assert output == expected
                for i in slots:
                    self.turns[i] += 1
            self.generated += sum(map(len, output.values()))
            self.high_water = max(self.high_water, self.used)
            return output

    started = time.monotonic()
    with EnvPool(config["env"]) as env:
        d = Monitor(model, tokenizer, batch=config["batch"], pages=pages)
        d.overflow = []
        d.generated = 0
        d.high_water = 0
        d.turns = [0] * config["batch"]
        runner = Runner(d, env)
        rows = runner.play(
            [origin(r["task"]) for r in batch["traces"]],
            batch["policy_seed"],
            TEMPERATURE,
            config["budget"] - batch["token_start"],
        )
        assert len(rows) == len(batch["traces"])
        assert d.generated == sum(map(tokens, rows)) == runner.counts["generated"]
        if force:
            assert rows == batch["traces"]
        assert runner.counts["resets"] == len(rows) and runner.counts["replay_actions"] == 0
        stats = dict(
            pages=pages,
            high_water=d.high_water,
            fixed_commands=force,
            iteration=batch["iteration"],
            overflow=d.overflow,
            generated=d.generated,
            actions=runner.counts["new_actions"],
            resets=runner.counts["resets"],
            splits=runner.counts["batch_splits"],
            rebuilds=runner.counts["last_slot_rebuilds"],
            trace_sha256=object_hash(rows),
            per_row=[object_hash(r) for r in rows],
            exact_rows=sum(r == w for r, w in zip(rows, batch["traces"], strict=True)),
        )
        del runner, d
        gc.collect()
        torch.cuda.empty_cache()
    stats["seconds"] = time.monotonic() - started
    print(stats, flush=True)
    return stats


def generate():
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    from tgte.identity import state_digest
    from tgte.policy import load_policy

    config = training_config(protocol(), *CASE)
    assert config == load(WORK / "config.json")
    source = load(PREFIX / "source.json")
    weights = PREFIX / "before_batch_18.safetensors"
    assert file_hash(weights) == source["adapter_sha256"]
    batch = load(WORK / f"episodes/{BATCH:05}.json.gz")
    assert batch["iteration"] == BATCH == source["progress"]["iteration"]
    assert batch["token_start"] == source["progress"]["generated"]
    assert batch["policy_seed"] == seed_for(CASE[-1], *CASE[:2], "update", BATCH)
    assert len(batch["traces"]) == config["batch"] and not batch["discarded"]
    assert all(r["start"] == 0 for r in batch["traces"])
    torch.manual_seed(CASE[-1])
    model, tokenizer = load_policy(CASE[0], train=True)
    result = set_peft_model_state_dict(model, load_file(weights, device="cpu"))
    assert not result.unexpected_keys
    assert state_digest(get_peft_model_state_dict(model)) == source["state_digest"]
    model.eval()
    runs = [run_once(model, tokenizer, config, batch, pages) for pages in [config["pages"], 512]]
    previous = load(WORK / f"episodes/{BATCH - 1:05}.json.gz")
    stress = run_once(model, tokenizer, config, previous, 173, force=True)
    assert state_digest(get_peft_model_state_dict(model)) == source["state_digest"]
    return dict(
        job="train-" + "-".join(map(str, CASE)),
        iteration=BATCH,
        source=source,
        expected_trace_sha256=object_hash(batch["traces"]),
        expected_per_row=[object_hash(r) for r in batch["traces"]],
        stress_trace_sha256=object_hash(previous["traces"]),
        batch_size=config["batch"],
        token_start=batch["token_start"],
        token_end=batch["token_end"],
        new_actions=batch["counts"]["new_actions"],
        training_rebuilds=batch["counts"].get("last_slot_rebuilds", 0),
        devices={
            os.environ.get("CUDA_VISIBLE_DEVICES", "0"): dict(
                sampled=runs,
                same_across_allocations=sum(
                    a == b for a, b in zip(runs[0]["per_row"], runs[1]["per_row"], strict=True)
                ),
                fixed=stress,
            )
        },
    )


def verify(data, root):
    cfg = training_config(protocol(), *CASE)
    assert data["batch_size"] == cfg["batch"] and data["iteration"] == BATCH
    assert data["devices"] and len(data["expected_per_row"]) == data["batch_size"]
    for device, entry in data["devices"].items():
        logged, large = entry["sampled"]
        fixed = entry["fixed"]
        assert fixed["pages"] == 173 and fixed["rebuilds"] == 1 and not fixed["splits"]
        assert fixed["fixed_commands"] and fixed["iteration"] == BATCH - 1
        assert fixed["trace_sha256"] == data["stress_trace_sha256"]
        assert fixed["exact_rows"] == data["batch_size"]
        assert logged["pages"] == cfg["pages"] < large["pages"]
        assert entry["same_across_allocations"] == sum(
            a == b for a, b in zip(logged["per_row"], large["per_row"], strict=True)
        )
        for row in [logged, large, fixed]:
            assert row["rebuilds"] == len(row["overflow"])
            assert row["high_water"] <= row["pages"] and row["resets"] == data["batch_size"]
            for hit in row["overflow"]:
                assert hit["idle_pages"] + hit["active_pages"] > row["pages"]
                assert 0 < hit["new_tokens_before_rebuild"] < row["generated"]
        for row in [logged, large]:
            assert not row["fixed_commands"] and row["iteration"] == BATCH
            assert row["exact_rows"] == sum(
                a == b for a, b in zip(row["per_row"], data["expected_per_row"], strict=True)
            )
            if row["exact_rows"] == data["batch_size"]:
                assert row["trace_sha256"] == data["expected_trace_sha256"]
                assert row["actions"] == data["new_actions"]
                assert row["generated"] == data["token_end"] - data["token_start"]
        print(
            "GPU",
            device,
            "identical under both page limits",
            entry["same_across_allocations"],
            "matching the retained rows",
            logged["exact_rows"],
            large["exact_rows"],
        )
    if (root / "updates.csv.gz").exists():
        from tgte.exposure import run_key

        steps = [
            r for r in table(root / "updates.csv.gz") if run_key(r) == CASE and int(r["iteration"]) == BATCH
        ]
        assert len(steps) == 1
        step = steps[0]
        for field in ("token_start", "token_end", "new_actions"):
            assert int(step[field]) == data[field]
        assert int(step["last_slot_rebuilds"]) == data["training_rebuilds"]
        assert int(step["groups"]) * GROUP == data["batch_size"]
    if (PREFIX / "source.json").exists():
        assert load(PREFIX / "source.json") == data["source"]
        assert file_hash(PREFIX / "before_batch_18.safetensors") == data["source"]["adapter_sha256"]
    if (WORK / f"episodes/{BATCH:05}.json.gz").exists():
        expected = load(WORK / f"episodes/{BATCH:05}.json.gz")["traces"]
        assert object_hash(expected) == data["expected_trace_sha256"]
        assert [object_hash(r) for r in expected] == data["expected_per_row"]
        assert (
            object_hash(load(WORK / f"episodes/{BATCH - 1:05}.json.gz")["traces"])
            == data["stress_trace_sha256"]
        )
    print("Verified fixed-command stress case and cross-checked sampling comparisons.")


def combine():
    devices = {}
    template = None
    for i in range(4):
        data = load(PREFIX.parent / f"gpu{i}/cache_recovery.json")
        observed = data.pop("devices")
        assert list(observed) == [str(i)]
        if template is None:
            template = data
        assert template == data
        devices.update(observed)
    return dict(template, devices=devices)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--combine", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for diagnostic checks")
    target = args.results / "cache_recovery.json"
    data = load(target) if args.verify else (combine() if args.combine else generate())
    verify(data, args.results)
    if not args.verify:
        save(target, data)
