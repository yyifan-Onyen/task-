"""One worker per device. Keep each parent's 32 episodes together on a card."""

import argparse
import fcntl
import os
import time

from tgte.browser import Browser
from tgte.core import TEMPERATURE, K, digest, load_spec, read, write
from tgte.lgte_screen import POLICIES, RESULT, RUN
from tgte.solve import BROWSING, SYSTEM, Model, jobs_for, model_info, rollout

BATCH = 96


def execute(policy):
    info = model_info(policy)
    variants = load_spec(RESULT / "pilot.json")["variants"]
    jobs = list(jobs_for(variants, "eval", policy))
    folder = RUN / "pilot" / policy
    folder.mkdir(parents=True, exist_ok=True)
    model = None
    with Browser() as browser:
        for i in range(0, len(jobs), BATCH):
            path = folder / f"{i:05}.json"
            chunk = jobs[i : i + BATCH]
            fingerprint = digest([info, K, TEMPERATURE, SYSTEM, BROWSING, chunk])
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
                except BlockingIOError:
                    continue
                if path.exists():
                    assert read(path)["key"] == fingerprint
                    continue
                if model is None:
                    model = Model(info)
                start = time.monotonic()
                rows = rollout(model, browser, chunk)
                seconds = time.monotonic() - start
                write(
                    path,
                    dict(
                        phase="eval",
                        model=info,
                        key=fingerprint,
                        seconds=seconds,
                        rows=rows,
                        gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                    ),
                )
                print(path, len(rows), f"{seconds:.2f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy", choices=POLICIES)
    execute(p.parse_args().policy)
