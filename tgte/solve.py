"""Frozen Qwen policies. Run independent, seed-addressed replicas on a single GPU."""

import argparse
import hashlib
import os
import re
import time
from pathlib import Path

from scripts.download import MODELS
from tgte.browser import Browser
from tgte.core import ROOT, TEMPERATURE, K, N, digest, load_spec, order, passes, product, read, seeds, write

SYSTEM = (
    "Buy a product matching the shopping instruction in this simulated store. Reply with exactly one action "
    "and no other text. Start by typing search[keywords] with a concise query. The Search field accepts text, "
    "so click[Search] has no effect. Use click[button text] on subsequent pages. Copy the code of a product link to "
    "open it. Buttons and options are marked on each page. Choose requested options by clicking their values. "
    "click[Buy Now] submits the current purchase and ends the session. Finish within the action limit."
)


NAVIGATION = (
    " Verify every requested phrase before buying. If the title already confirms all the requested phrases, "
    "you can buy directly. Otherwise inspect click[Features] or click[Description] to check missing evidence. "
    "On a detail page, use click[< Prev] to return to the product before any other click. "
    "Only buttons on the current page work. To compare another product, use click[< Prev] on the product page."
)


BROWSING = (
    " If unsure whether a product meets a requirement, check Features or Description. "
    "When the title provides enough evidence, you can buy directly. "
    "Use only buttons shown in the current observation."
)


def model_info(policy, adapter_seed=20261228, env="webshop"):
    size = policy.split("-")[0]
    name, commit = MODELS["selector" if size == "32b" else size]
    path = (
        Path(os.environ["HF_HOME"]) / "hub" / ("models--" + name.replace("/", "--")) / "snapshots" / commit
    )
    assert (path / "config.json").is_file()
    info = dict(policy=policy, name=name, revision=commit, path=str(path))
    if policy.endswith("-lora"):
        adapter = ROOT / f"runs/{size}/{env}/baseline/seed-{adapter_seed}/adapter"
        config = read(adapter / "adapter_config.json")
        assert config["base_model_name_or_path"].endswith(commit) and config["r"] == 16
        info.update(
            adapter=str(adapter),
            adapter_seed=adapter_seed,
            adapter_sha256=hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
        )
    return info


class Model:
    def __init__(self, info):
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        self.lora = None
        if "adapter" in info:
            self.lora = LoRARequest("baseline", 1, info["adapter"])
        awq = info["policy"] == "32b"
        self.engine = LLM(
            model=info["path"],
            dtype="half" if awq else "bfloat16",
            quantization="awq_marlin" if awq else None,
            enable_lora=bool(self.lora),
            max_lora_rank=16,
            max_model_len=32768,
            gpu_memory_utilization=0.88,
            max_num_seqs=40,
            max_num_batched_tokens=6144,
            enforce_eager=True,
            enable_prefix_caching=True,
            disable_log_stats=True,
            seed=233,
        )
        self.tok = self.engine.get_tokenizer()

    def generate(self, prompts, keys, choices=None, max_tokens=48):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        params = [
            SamplingParams(
                temperature=TEMPERATURE,
                top_p=1,
                top_k=-1,
                max_tokens=max_tokens if choices is None else 10,
                seed=int(digest(key)[:8], 16),
                structured_outputs=StructuredOutputsParams(choice=choices[i]) if choices else None,
            )
            for i, key in enumerate(keys)
        ]
        rows = self.engine.generate(prompts, params, use_tqdm=False, lora_request=self.lora)
        return [
            dict(
                raw=r.outputs[0].text,
                input_tokens=len(r.prompt_token_ids),
                output_tokens=len(r.outputs[0].token_ids),
                seed=p.seed,
            )
            for r, p in zip(rows, params, strict=True)
        ]


def prompt(row, system=SYSTEM, limit=K, chat_tokenizer=None):
    if row.get("task", {}).get("navigation") == "verify-v1":
        system += NAVIGATION
    guided = row.get("task", {}).get("navigation") == "verify-v2"
    if guided:
        system += BROWSING
    messages = [dict(role="system", content=system)]
    seen = {}
    for i, state in enumerate(row["frames"]):
        obs = state["obs"]
        detail = (
            "[button] < Prev [button_]" in obs
            and "[button] Buy Now [button_]" not in obs
            and "Total results:" not in obs
        )
        if len(obs) > 400 and obs in seen:
            obs = f"Exactly the same observation as at step {seen[obs]}."
        else:
            seen[obs] = i
        obs = re.sub(r"[ \t]+", " ", obs).replace(
            "[button] Search [button_]", "Search field: search[keywords]"
        )
        if guided and detail:
            obs += "\nThe Buy Now button is absent. Use click[< Prev] to return to the product page."
        messages.append(dict(role="user", content=f"Step {i} ({limit - i} actions left)\n{obs}"))
        if i < len(row["steps"]):
            messages.append(dict(role="assistant", content=row["steps"][i]["raw"]))
    if chat_tokenizer is not None:
        return chat_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = ""
    for message in messages:
        if message["role"] != "assistant":
            text += "<|im_start|>" + message["role"] + "\n"
        text += message["content"] + "<|im_end|>\n"
        if message["role"] == "user":
            text += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return text


def action(raw):
    line = raw.strip().split("\n")[0]
    return re.sub(r"^(?:Action\s*:|>)\s*", "", line, flags=re.I).strip().strip('"\x60').lower()


def outcome(frame):
    return order(product(frame["asin"]), frame["options"]) if frame["done"] else None


def rollout(model, browser, jobs):
    starts = browser.send([[i, [j["task"], j["edit"], j["seed"]], []] for i, j in enumerate(jobs)])
    rows = [dict(**j, frames=f, steps=[]) for j, f in zip(jobs, starts, strict=True)]
    for turn in range(K):
        active = [i for i, r in enumerate(rows) if not r["frames"][-1]["done"]]
        if not active:
            break
        calls = model.generate([prompt(rows[i]) for i in active], [[jobs[i]["seed"], turn] for i in active])
        for i, call in zip(active, calls, strict=True):
            rows[i]["steps"].append(dict(**call, action=action(call["raw"])))
        states = browser.send([[i, None, [rows[i]["steps"][-1]["action"]]] for i in active])
        for i, f in zip(active, states, strict=True):
            rows[i]["frames"].extend(f)
    for r in rows:
        last = r["frames"][-1]
        if isinstance(r["edit"], list) or r.get("lete"):
            from tgte.linked import listed_order

            purchase = listed_order(product(last["asin"]), last["options"]) if last["done"] else None
        else:
            purchase = outcome(last)
        r["ok"] = passes(r["task"], purchase, r["edit"])
        r["native"] = last["native"]
    return rows


def jobs_for(variants, phase, policy, n=N):
    for v in variants:
        for i in range(n):
            key = [phase, policy, v["task"]["id"], v["edit"], i]
            yield dict(**v, repeat=i, seed=int(digest(key)[:8], 16))


def execute(
    variants,
    phase,
    policy,
    out,
    shard=0,
    shards=1,
    batch=32,
    adapter_seed=20261228,
    batch_shard=0,
    batch_shards=1,
):
    info = model_info(policy, adapter_seed)
    jobs = list(jobs_for(variants, phase, policy))[shard::shards]
    pending = []
    for start in range(0, len(jobs), batch):
        # Replicate a slow policy on newly idle cards without changing a batch's
        # input order, cache key, model, or deterministic per-episode seed.
        if (start // batch) % batch_shards != batch_shard:
            continue
        file = out / f"{shard:02}-{start:05}.json"
        chunk = jobs[start : start + batch]
        key = digest([info, phase, K, TEMPERATURE, SYSTEM, chunk])
        if file.exists():
            if read(file)["key"] != key:
                raise RuntimeError(f"Different run already exists in {file}")
            continue
        pending.append((file, chunk, key))
    if not pending:
        return
    with Browser() as browser:
        model = Model(info)
        for file, chunk, key in pending:
            start = time.monotonic()
            rows = rollout(model, browser, chunk)
            seconds = time.monotonic() - start
            write(file, dict(phase=phase, model=info, key=key, seconds=seconds, rows=rows))
            print(file, "wins", sum(r["ok"] for r in rows), "/", len(rows), f"{seconds:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["probe", "screen", "eval"])
    p.add_argument("policy", choices=["32b", "4b", "4b-lora", "8b", "8b-lora"])
    p.add_argument("spec", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--batch-shard", type=int, default=0)
    p.add_argument("--batch-shards", type=int, default=1)
    p.add_argument("--adapter-seed", type=int, default=20261228)
    a = p.parse_args()
    if not 0 <= a.shard < a.shards:
        p.error("invalid shard")
    if not 0 <= a.batch_shard < a.batch_shards or a.batch <= 0:
        p.error("invalid batch assignment")
    if a.phase == "probe":
        variants = [dict(task=t, edit=None) for t in seeds(a.spec)]
    else:
        variants = load_spec(a.spec)["variants"]
    execute(
        variants,
        a.phase,
        a.policy,
        a.out,
        a.shard,
        a.shards,
        a.batch,
        a.adapter_seed,
        a.batch_shard,
        a.batch_shards,
    )


if __name__ == "__main__":
    main()
