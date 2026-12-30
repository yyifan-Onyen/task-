"""Restartable four-GPU schedule. Run after the two WebShop tables are sealed."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from tgte.core import read
from tgte.lete_pool import SIZES, R, W

LOG = W / "logs"
LOG.mkdir(parents=True, exist_ok=True)
DEVICES = list(range(4))
PY = sys.executable


def invoke(gpu, module, *args):
    name = "-".join(map(str, (module, *args, gpu)))
    path = LOG / (name + ".log")
    print(time.asctime(), name, flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu) if gpu is not None else "")
    with path.open("a") as log:
        proc = subprocess.run(
            [PY, "-m", "tgte.lete_" + module, *map(str, args)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        print(path.read_text()[-1600:], flush=True)
        raise RuntimeError(f"{name} failed, see {path}")


def fan(fn):
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fn, DEVICES))


def dual(gpu, module, *args):
    if gpu < 2:
        invoke(gpu, module, *args, "4b")
    invoke(gpu, module, *args, "8b")


def fit(gpu, c):
    env, s, run = c["env"], c["size"], c["run"]
    if not (R / "training" / env / s / (run + ".json")).exists():
        if env == "solver":
            invoke(gpu, "value", "train", s, run)
        else:
            invoke(gpu, "editor", env, s, run)
    if env == "solver" and not (R / "value" / s / (run + ".json")).exists():
        invoke(gpu, "value", "eval", s, run)


def pilot():
    # ALF screening can overlap WebShop dev scoring. No editor trains before both dev runs finish.
    def worker(gpu):
        if gpu < 2:
            s = SIZES[gpu]
            if not (R / f"dev-{s}-prompt.json").exists():
                invoke(gpu, "editor", "dev", s, "prompt")
        if not (R / "alf-split.json").exists():
            dual(gpu, "alf", "alf-screen")

    fan(worker)
    if not (R / "alf-split.json").exists():
        invoke(None, "alf", "alf-screen")


def fit_all(solver):
    queue = [c for c in read(R / "manifest.json") if (c["env"] == "solver") == solver]
    queue.sort(key=lambda c: (c["size"] == "4b", c["env"] == "alf"))

    def consume(gpu):
        while queue:
            try:
                c = queue.pop(0)
            except IndexError:
                return
            fit(gpu, c)

    fan(consume)
    if not solver:

        def simulate(gpu):
            s = SIZES[gpu % 2]
            part = "dev" if gpu < 2 else "train"
            if not (R / f"{part}-{s}-lete0.json").exists():
                invoke(gpu, "editor", part, s, "lete0")

        fan(simulate)


def score(env, t):
    if all(
        (R / "evaluation" / env / s / ("results.json" if not t else f"history-{t}.json")).exists()
        for s in SIZES
    ):
        return
    if t:
        fan(lambda gpu: invoke(gpu, "eval", env, "propose", t, SIZES[gpu // 2], gpu % 2, 2))
    else:
        invoke(None, "eval", env, "lock")
    fan(lambda gpu: dual(gpu, "eval", env, "score", t))
    invoke(None, "eval", env, "collect", t)


def schedule(which):
    assert (R / "feedback-cv.json").exists()
    if which in ("pilot", "all"):
        pilot()
    if which in ("tables", "all") and not (R / "alf-table.json").exists():
        fan(lambda gpu: dual(gpu, "alf", "alf-table"))
        invoke(None, "alf", "alf-table")
    if which in ("editor", "all"):
        fit_all(False)
    for env in ("web", "alf"):
        if which in (env, "all"):
            for t in [1, 2, 3, 0] if env == "web" else [1, 2, 0]:
                score(env, t)
    if which in ("value", "all"):
        fit_all(True)
    print("finished", which, time.asctime(), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument(
        "stage",
        choices=["all", "pilot", "tables", "editor", "web", "alf", "value"],
        default="all",
        nargs="?",
    )
    schedule(a.parse_args().stage)
