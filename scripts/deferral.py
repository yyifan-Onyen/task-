"""Exploratory ablation removing every prefix but retaining the deferral list.

The frozen three-arm trial has priority. The two plans use one exclusive lock.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import signal
import sys

from scripts import matrix
from scripts.status import progress
from tgte.identity import file_hash, object_hash
from tgte.io import load, save
from tgte.splits import ROOT
from tgte.study import RUNS, Job, jobs, protocol, training_config


def definition():
    digest, filename = (ROOT / "configs/deferral.sha256").read_text().split()
    if digest != file_hash(ROOT / filename):
        raise RuntimeError("The supplementary design was edited")
    rule = load(ROOT / filename)
    assert rule["source"] == "self" and rule["arm"] == "deferred"
    return rule


def study(n=3):
    cfg = protocol()
    settings = definition()
    assert settings["seeds"] == cfg["seeds"] and 1 <= n <= len(cfg["seeds"])
    return dict(cfg, arms=[settings["arm"]], seeds=cfg["seeds"][:n])


def expected(path):
    original = load(path / "self/starts.json.gz")
    evidence = load(path / "self/evidence.json.gz")
    ids = [
        k
        for k, rec in evidence.items()
        if not rec["selected"] and not rec["original_wins"] and len(set(rec["initial_rewards"])) == 1
    ]
    assert ids == original["deferred"] and set(ids).isdisjoint(original["starts"])
    return {"deferred": ids, "starts": {}}


def prepare(cfg, write=False):
    for size in cfg["models"]:
        for env in cfg["envs"]:
            path = RUNS / size / env
            distilled = expected(path)
            artifact = path / "deferred/starts.json.gz"
            identity = {
                "origin": "self",
                "source": file_hash(path / "self/starts.json.gz"),
                "deferred_tasks": len(distilled["deferred"]),
                "deferred_sha256": object_hash(distilled["deferred"]),
            }
            if write and not artifact.exists():
                save(artifact, distilled)
                save(artifact.parent / "source.json", identity)
            assert load(artifact) == distilled and load(artifact.parent / "source.json") == identity
            print(
                size,
                env,
                "deferred",
                identity["deferred_tasks"],
                "replayed starts",
                len(distilled["starts"]),
            )


def control_jobs(cfg, extended=False):
    # Run longest jobs first to avoid leaving several GPUs idle at the end.
    result = []
    for size in cfg["models"]:
        for env, spec in cfg["envs"].items():
            folder = RUNS / size / env / "deferred"
            rank = (int(size == "4b"), ["sciworld", "alfworld", "webshop"].index(env))
            for j, seed in enumerate(cfg["seeds"]):
                name = f"{size}-{env}-deferred-{seed}"
                path = folder / f"seed-{seed}"
                command = (
                    sys.executable,
                    "-m",
                    "scripts.deferral",
                    "train",
                    "--size",
                    size,
                    "--env",
                    env,
                    "--seed",
                    str(seed),
                    "--budget",
                    str(spec["budget"]),
                )
                result.append(
                    Job(
                        "train-" + name,
                        "train",
                        (folder / "starts.json.gz",),
                        path / "complete.json",
                        command,
                        (0, *rank, j),
                    )
                )
                parts = ["test", "extended"] if extended and env == "sciworld" else ["test"]
                for part in parts:
                    cmd = (
                        sys.executable,
                        "-m",
                        "scripts.sample",
                        env,
                        size,
                        part,
                        "--batch",
                        str(spec["test_batch"]),
                        "--temperature",
                        str(cfg["evaluation_temperature"]),
                        "--adapter",
                        str(path / "adapter"),
                    )
                    prereq = (path / "complete.json", path / "adapter/adapter_model.safetensors")
                    if part == "extended":
                        prereq += (path / "test/summary.json",)
                    result.append(
                        Job(
                            part + "-" + name,
                            part,
                            prereq,
                            path / part / "summary.json",
                            cmd,
                            (1 if part == "test" else 2, *rank, j),
                        )
                    )
    return sorted(result, key=lambda r: r.priority)


def train(model, env, seed):
    from tgte.train import learn

    cfg = study()
    assert seed in cfg["seeds"] and model in cfg["models"] and env in cfg["envs"]
    path = RUNS / model / env
    assert expected(path) == load(path / "deferred/starts.json.gz")
    learn(training_config(cfg, model, env, "deferred", seed), path / "deferred" / f"seed-{seed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "status", "train", "plan"])
    parser.add_argument("--n-seeds", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--size")
    parser.add_argument("--env")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--ongoing", nargs="*", default=[])
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    cfg = study(args.n_seeds)
    queue = control_jobs(cfg, args.extended)
    if args.action == "train":
        if args.env not in cfg["envs"] or cfg["envs"][args.env]["budget"] != args.budget:
            parser.error("Use the frozen environment budget")
        train(args.size, args.env, args.seed)
    elif args.action == "plan":
        print(
            len(queue),
            "jobs",
            sum(x["budget"] for x in cfg["envs"].values()) * len(cfg["models"]) * len(cfg["seeds"]),
            "training tokens",
        )
        for item in queue:
            print(item.name)
    elif args.action == "prepare":
        prepare(cfg, True)
    elif args.action == "status":
        print(json.dumps(progress(queue)))
    else:
        if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
            parser.error("Choose distinct nonnegative GPU indexes")
        if not all(j.done() for j in jobs(protocol())):
            raise RuntimeError("Finish the primary experiment before assigning GPUs to the ablation")
        prepare(cfg, True)

        def stop(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        matrix.LOGS.mkdir(exist_ok=True, parents=True)
        with (RUNS / ".matrix.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return matrix.run(queue, args.gpus, args.ongoing, 1)


if __name__ == "__main__":
    sys.exit(main())
