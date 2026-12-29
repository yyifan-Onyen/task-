"""Frozen experimental design and the individual jobs it implies."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from tgte.identity import file_hash
from tgte.io import load
from tgte.rollout import GROUP, TEMPERATURE
from tgte.splits import ROOT, SEED

RUNS = ROOT / "runs"
PROTOCOL = ROOT / "configs/study.json"
STAGES = ("initial", "nominate", "self", "reference", "train", "test", "extended")


def protocol():
    for metadata in ("protocol", "extended", "analysis"):
        for line in (ROOT / f"configs/{metadata}.sha256").read_text().splitlines():
            expected, file = line.split()
            if file_hash(ROOT / file) != expected:
                raise RuntimeError(f"Modified protocol input {file}")
    plan = load(PROTOCOL)
    if (plan["group"], plan["temperature"], plan["preparation_seed"]) != (GROUP, TEMPERATURE, SEED):
        raise RuntimeError("Sampling parameters differ from protocol")
    return plan


def training_config(plan, size, env, arm, seed):
    entry = plan["envs"][env]
    local = {k: entry[k] for k in ("budget", "batch", "pages")}
    return dict(model=size, env=env, arm=arm, seed=seed, **local, **plan["policy"])


@dataclass(frozen=True)
class Job:
    name: str
    stage: str
    requires: tuple[Path, ...]
    output: Path
    command: tuple[str, ...]
    priority: tuple[int, ...]

    def ready(self):
        return all(p.is_file() for p in self.requires)

    def done(self):
        return self.output.is_file()


def jobs(plan):
    """Emit the dependency graph. Each job has exclusive use of one GPU."""
    commands = []

    def add(name, stage, deps, output, arguments, priority):
        executable = sys.executable
        if stage == "nominate":
            local = ROOT / ".venv-selector/bin/python"
            executable = os.environ.get(
                "SELECTOR_PYTHON", str(local) if local.is_file() else sys.executable
            )
        command = (executable, "-m", *(str(x) for x in arguments))
        commands.append(Job(name, stage, tuple(deps), output, command, priority))

    for size in plan["models"]:
        for env, spec in plan["envs"].items():
            folder = RUNS / size / env
            cell = f"{size}-{env}"
            initial = folder / "train/summary.json"
            nomination = folder / "nominations/summary.json"
            # Schedule heavier work first within each stage.
            rank = (int(size == "4b"), ["sciworld", "alfworld", "webshop"].index(env))
            add(
                "initial-" + cell,
                "initial",
                [],
                initial,
                ["scripts.sample", env, size, "train", "--batch", spec["initial_batch"][size]],
                (0, *rank),
            )
            add(
                "nominate-" + cell,
                "nominate",
                [initial],
                nomination,
                ["scripts.nominate", folder, "--batch", plan["selector_batch"]],
                (1, *rank),
            )
            for arm in ["self", "reference"]:
                deps = [initial] if arm == "self" else [initial, nomination]
                add(
                    arm + "-" + cell,
                    arm,
                    deps,
                    folder / arm / "selection.json",
                    ["scripts.probe", env, size, arm, "--batch", spec["probe_batch"][size]],
                    (2, *rank),
                )
            test_args = [
                "scripts.sample",
                env,
                size,
                "test",
                "--batch",
                spec["test_batch"],
                "--temperature",
                plan["evaluation_temperature"],
            ]
            add(
                "test-" + cell + "-base",
                "test",
                [initial],
                folder / "test/summary.json",
                test_args,
                (3, *rank),
            )
            if env == "sciworld":
                extra_args = [*test_args[:3], "extended", *test_args[4:]]
                add(
                    "extended-" + cell + "-base",
                    "extended",
                    [folder / "test/summary.json"],
                    folder / "extended/summary.json",
                    extra_args,
                    (100, *rank),
                )
            for i, seed in enumerate(plan["seeds"]):
                for j, arm in enumerate(plan["arms"]):
                    run = folder / arm / f"seed-{seed}"
                    key = f"{cell}-{arm}-{seed}"
                    cfg = training_config(plan, size, env, arm, seed)
                    args = ["tgte.train", env, size, arm]
                    for k, v in cfg.items():
                        if k not in ("env", "model", "arm"):
                            args += ["--" + k.replace("_", "-"), v]
                    needs = [initial]
                    if arm != "baseline":
                        needs += [folder / arm / "selection.json", folder / arm / "starts.json.gz"]
                    add("train-" + key, "train", needs, run / "complete.json", args, (4 + i * 2, *rank, j))
                    add(
                        "test-" + key,
                        "test",
                        [run / "complete.json", run / "adapter/adapter_model.safetensors"],
                        run / "test/summary.json",
                        [*test_args, "--adapter", run / "adapter"],
                        (5 + i * 2, *rank, j),
                    )
                    if env == "sciworld":
                        add(
                            "extended-" + key,
                            "extended",
                            [run / "test/summary.json", run / "adapter/adapter_model.safetensors"],
                            run / "extended/summary.json",
                            [*extra_args, "--adapter", run / "adapter"],
                            (101, *rank, i, j),
                        )
    return sorted(commands, key=lambda x: x.priority)
