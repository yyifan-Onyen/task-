"""Isolated native simulators with batched, ordered reset/replay/step calls."""

from __future__ import annotations

import json
import os
import select
import subprocess
import time

from tgte.splits import ROOT


class EnvPool:
    def __init__(self, env: str, workers=None, timeout=300):
        self.env = env
        self.timeout = timeout
        self.stats = dict(seconds=0.0, resets=0, actions=0, requests=0)
        self.procs = []
        n = workers or {"alfworld": 4, "sciworld": 1, "webshop": 3}[env]
        for _ in range(n):
            self.procs.append(
                subprocess.Popen(
                    [str(ROOT / "scripts/env_python.sh"), env, "-m", "tgte.native", env],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    cwd=ROOT,
                    start_new_session=True,
                )
            )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        for p in self.procs:
            if p.poll() is None:
                p.stdin.close()
        for p in self.procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 15)
                p.wait(timeout=20)
            p.stdout.close()

    def send(self, commands):
        start = time.monotonic()
        shards = [[] for _ in self.procs]
        for slot, task, actions in commands:
            shards[slot % len(self.procs)].append([slot, task, actions])
            self.stats["resets"] += int(task is not None)
        for p, groups in zip(self.procs, shards, strict=True):
            if groups:
                p.stdin.write(json.dumps(groups, ensure_ascii=False) + "\n")
                p.stdin.flush()
        out = {}
        for p, groups in zip(self.procs, shards, strict=True):
            if groups:
                if not select.select([p.stdout], [], [], self.timeout)[0]:
                    raise TimeoutError(f"{self.env} timed out on slots {[x[0] for x in groups]}")
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError(f"{self.env} process {p.pid} died with {p.poll()}")
                for slot, frames in json.loads(line):
                    if isinstance(frames, dict) and "error" in frames:
                        raise RuntimeError(f"{self.env} slot {slot}\n" + frames["error"])
                    out[slot] = frames
        self.stats["actions"] += sum(len(out[s]) - int(t is not None) for s, t, _ in commands)
        self.stats["seconds"] += time.monotonic() - start
        self.stats["requests"] += 1
        return out
