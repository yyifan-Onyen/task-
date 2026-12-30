"""One-device TTE inference with exact resumption, separate trials and held-out retests."""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache

from scripts.tte_models import MODELS, model_path
from tgte.browser import Browser
from tgte.core import TEMPERATURE, K, N, digest, instruction, passes, read
from tgte.lgte_pool import purchase
from tgte.solve import BROWSING, SYSTEM, action, prompt
from tgte.transfer import LIMIT
from tgte.transfer import SYSTEM as HOME
from tgte.tte_pool import R, W, load_gzip

HOUSE = HOME + (
    " Find the item first, take it, then do all requested operations while carrying it before putting it down."
    " For example, to put a clean cup in a cabinet after taking cup 1, use go to sinkbasin 1,"
    " clean cup 1 with sinkbasin 1, go to cabinet 1, open cabinet 1 if closed, put cup 1 in/on cabinet 1."
    " Heat in a microwave and cool in a fridge. Send only the next command."
)
CONTEXT = 16384
BLOCK = {"web": 20, "alf": 15}
SETTINGS = dict(
    temperature=TEMPERATURE,
    top_k=-1,
    top_p=1.0,
    stop=["\n"],
    seed_bits=60,
    context=CONTEXT,
    chat_date="30 Dec 2026",
    thinking=False,
    version=1,
)


class ParallelEnvironments(ExitStack):
    """Reuse a simulator per eight replicas, keeping the native states distinct."""

    def __init__(self, env):
        super().__init__()
        self.workers = 5 if env == "alf" else 3
        self.kind = "lete-alf" if env == "alf" else "webshop"

    def __enter__(self):
        super().__enter__()
        self.envs = [self.enter_context(Browser(self.kind)) for _ in range(self.workers)]
        self.pool = self.enter_context(ThreadPoolExecutor(self.workers))
        return self

    def send(self, commands):
        parts = [[] for _ in self.envs]
        for j, c in enumerate(commands):
            parts[(c[0] // N) % len(parts)].append((j, c))
        futures = [
            (p, self.pool.submit(b.send, [c for _, c in p]))
            for p, b in zip(parts, self.envs, strict=True)
            if p
        ]
        out = [None] * len(commands)
        for part, future in futures:
            for (j, _), frames in zip(part, future.result(), strict=True):
                out[j] = frames
        return out


class Policy:
    def __init__(self, alias):
        from vllm import LLM

        # A second card may reach this model while the snapshot is still being populated.
        expected = model_path(alias) / "model.safetensors.index.json"
        for attempt in range(120):
            if expected.is_file() and (expected.parent / "tokenizer.json").exists():
                files = set(read(expected)["weight_map"].values())
                if all((expected.parent / name).is_file() for name in files):
                    break
            if attempt % 6 == 0:
                print("Waiting for all pinned weight shards", alias, flush=True)
            time.sleep(5)
        else:
            raise FileNotFoundError(f"Incomplete snapshot for {alias}")
        kw = {"limit_mm_per_prompt": {"image": 0}} if alias.startswith("g") else {}
        self.engine = LLM(
            model=str(model_path(alias)),
            dtype="bfloat16",
            max_model_len=CONTEXT,
            gpu_memory_utilization=0.90,
            max_num_seqs=128,
            max_num_batched_tokens=8192,
            enforce_eager=True,
            enable_prefix_caching=True,
            disable_log_stats=True,
            generation_config="vllm",
            seed=233,
            **kw,
        )
        self.tok = self.engine.get_tokenizer()
        self.stops = read(model_path(alias) / "generation_config.json")["eos_token_id"]

    def apply_chat_template(self, messages, **kwargs):
        # Feed token IDs to avoid a second BOS token on Llama and Gemma.
        return self.render(tuple((m["role"], m["content"]) for m in messages))

    @lru_cache(maxsize=512)
    def render(self, messages):
        tokens = self.tok.apply_chat_template(
            [dict(role=role, content=text) for role, text in messages],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            date_string=SETTINGS["chat_date"],
            return_dict=False,
        )
        if hasattr(tokens, "input_ids"):
            tokens = tokens.input_ids
        return list(tokens)

    def act(self, rows, env, turn):
        from vllm import SamplingParams

        system, limit, cap = (SYSTEM, K, 48) if env == "web" else (HOUSE, LIMIT, 24)
        tokens = [prompt(r, system, limit, self) for r in rows]
        inputs = [
            dict(prompt_token_ids=x if len(x) <= CONTEXT - cap else x[:768] + x[-(CONTEXT - cap - 768) :])
            for x in tokens
        ]
        params = [
            SamplingParams(
                temperature=TEMPERATURE,
                top_k=-1,
                top_p=1.0,
                max_tokens=cap,
                stop=SETTINGS["stop"],
                stop_token_ids=self.stops,
                seed=int(digest([r["seed"], turn])[:15], 16),
            )
            for r in rows
        ]
        outputs = self.engine.generate(inputs, params, use_tqdm=False)
        for r, response, ids, p in zip(rows, outputs, tokens, params, strict=True):
            output = response.outputs[0]
            r["steps"].append(
                dict(
                    raw=output.text,
                    action=action(output.text),
                    seed=p.seed,
                    input_tokens=len(response.prompt_token_ids),
                    truncated=len(ids) - len(response.prompt_token_ids),
                    output_tokens=len(output.token_ids),
                )
            )


def play(env, policy, browser, jobs):
    frames = browser.send([[i, [j["task"], j["edit"], j["seed"]], []] for i, j in enumerate(jobs)])
    rows = [dict(**j, frames=f, steps=[]) for j, f in zip(jobs, frames, strict=True)]
    for turn in range(K if env == "web" else LIMIT):
        active = [i for i, r in enumerate(rows) if not r["frames"][-1]["done"]]
        if not active:
            break
        policy.act([rows[i] for i in active], env, turn)
        states = browser.send([[i, None, [rows[i]["steps"][-1]["action"]]] for i in active])
        for i, f in zip(active, states, strict=True):
            rows[i]["frames"].extend(f)
    for r in rows:
        last = r["frames"][-1]
        r["ok"] = passes(r["task"], purchase(last), r["edit"]) if env == "web" else last["won"]
        assert r["instruction"] in r["frames"][0]["obs"]
    return rows


def blocks(env, alias, stage):
    menus = load_gzip(R / f"{env}-menus.json.gz")
    versions = []
    for i, m in sorted(menus.items()):
        indices = [-1] if stage in ("base", "rebase") else range(len(m["choices"]))
        for j in indices:
            edit = m["choices"][j]["edit"] if j >= 0 else None
            if env == "web":
                request = instruction(m["task"], edit)
            else:
                request = m["choices"][j]["instruction"] if j >= 0 else m["task"]["original"]
            versions.append(dict(task=m["task"], edit=edit, j=j, instruction=request))
    for pos in range(0, len(versions), BLOCK[env]):
        jobs = []
        for v in versions[pos : pos + BLOCK[env]]:
            for repeat in range(N):
                seed = int(digest(["tte", env, alias, stage, v["task"]["id"], v["edit"], repeat])[:15], 16)
                jobs.append(dict(**v, repeat=repeat, seed=seed))
        path = W / env / stage / alias / f"{pos:04}.json.gz"
        prompt_config = [SYSTEM, BROWSING, K, 48] if env == "web" else [HOUSE, LIMIT, 24]
        key = digest([SETTINGS, prompt_config, MODELS[alias], stage, jobs])
        yield path, jobs, key


@lru_cache(maxsize=2)
def selection_hash(env):
    """Retest blocks record both sealed selection artifacts, without reading any decisions."""
    return digest(
        [
            hashlib.sha256((R / f"{env}-{suffix}").read_bytes()).hexdigest()
            for suffix in ("lock.json", "predictions.json.gz", "stress-lock.json.gz")
        ]
    )


def execute(env, alias, stages, max_blocks=None):
    policy = browser = None
    count = 0
    with ExitStack() as stack:
        for stage in stages:
            provenance = selection_hash(env) if stage in ("retest", "rebase") else None
            for path, jobs, key in blocks(env, alias, stage):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.with_suffix(".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if path.exists():
                        data = load_gzip(path)
                        if data["key"] != key or data.get("selection_hash") != provenance:
                            raise ValueError(f"{path} changed")
                        continue
                    if policy is None:
                        browser = stack.enter_context(ParallelEnvironments(env))
                        policy = Policy(alias)
                        stack.callback(policy.engine.llm_engine.engine_core.shutdown, timeout=10)
                        stack.callback(policy.render.cache_clear)
                    start = time.monotonic()
                    rows = play(env, policy, browser, jobs)
                    seconds = time.monotonic() - start
                    block = dict(
                        key=key,
                        selection_hash=provenance,
                        model=MODELS[alias],
                        policy=alias,
                        stage=stage,
                        env=env,
                        gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                        settings=SETTINGS,
                        rows=rows,
                        seconds=seconds,
                    )
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(
                        gzip.compress(json.dumps(block, ensure_ascii=False).encode(), 2, mtime=0)
                    )
                    tmp.replace(path)
                    print(path, len(rows), sum(r["ok"] for r in rows), round(seconds, 3), flush=True)
                    count += 1
                    if count == max_blocks:
                        return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    p.add_argument("model", choices=MODELS)
    p.add_argument("stages", nargs="+", choices=["base", "table", "retest", "rebase"])
    p.add_argument("--max-blocks", type=int)
    args = p.parse_args()
    execute(args.env, args.model, args.stages, args.max_blocks)
