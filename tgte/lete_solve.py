"""Frozen WebShop evaluation, restartable blocks with disjoint trial/final seeds."""

import argparse
import fcntl
import os
import time

from tgte.browser import Browser
from tgte.core import TEMPERATURE, K, digest, read, write
from tgte.lete_pool import SIZES, R, W
from tgte.solve import BROWSING, SYSTEM, Model, jobs_for, model_info, rollout


class Solver(Model):
    def __init__(self, info):
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        self.lora = LoRARequest("solver", 1, info["adapter"])
        self.engine = LLM(
            model=info["path"],
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=16,
            max_model_len=32768,
            gpu_memory_utilization=0.9,
            max_num_seqs=128,
            max_num_batched_tokens=8192,
            enforce_eager=True,
            enable_prefix_caching=True,
            disable_log_stats=True,
            seed=233,
        )
        self.tok = self.engine.get_tokenizer()


def table_paths(stage):
    split = read(R / "split.json")
    if stage == "table":
        return [W / "menu" / (i + ".json") for i in split["train"] + split["dev"]]
    return [
        W / "supplement" / (i + ".json") for i in read(R / "augment.json")["ids"] if i not in split["test"]
    ]


def table_blocks(stage):
    for path in table_paths(stage):
        while not path.exists():
            time.sleep(2)
        m = read(path)
        v = [dict(task=m["task"], edit=x["edit"]) for x in m["choices"]]
        for j in range(0, len(v), 24):
            yield f"{path.stem}-{j:03}", v[j : j + 24]


def execute(size, stage, blocks, info=None, solver=None, browser=None):
    info = info or model_info(size + "-lora")
    folder = W / stage / size
    folder.mkdir(parents=True, exist_ok=True)
    tag = "lete-" + stage
    if browser is None:
        with Browser() as b:
            return execute(size, stage, blocks, info, solver, b)
    for name, variants in blocks:
        path = folder / (name + ".json")
        jobs = list(jobs_for(variants, tag, info["policy"]))
        fingerprint = digest([info, K, TEMPERATURE, SYSTEM, BROWSING, jobs])
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists():
                assert read(path)["key"] == fingerprint
                continue
            if solver is None:
                solver = Solver(info)
            start = time.monotonic()
            rows = rollout(solver, browser, jobs)
            seconds = time.monotonic() - start
            write(
                path,
                dict(
                    key=fingerprint,
                    model=info,
                    phase=tag,
                    rows=rows,
                    seconds=seconds,
                    gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                ),
            )
            print(path, len(rows), round(seconds, 2), round(len(rows) / seconds, 2), flush=True)
    return solver


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["table", "extra"])
    p.add_argument("size", choices=SIZES)
    args = p.parse_args()
    execute(args.size, args.stage, table_blocks(args.stage))
