"""Read each LoRA policy's block 30 output on its own original pre-purchase page."""

import argparse
import time

import numpy as np

from tgte.core import digest, instruction, load_spec
from tgte.latent_check import text
from tgte.lgte_pool import records, typical
from tgte.lgte_screen import POLICIES, RESULT, RUN
from tgte.solve import model_info
from tgte.study import key

LAYER = 30


def parents():
    grouped = {}
    for v in load_spec(RESULT / "pilot.json")["variants"]:
        grouped.setdefault(v["task"]["id"], []).append(v)
    assert len(grouped) == 120
    return grouped


def atoms(group):
    return {digest(e): e for v in group for e in v["edit"]}


def extract(policy, shard, shards):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    info = model_info(policy)
    folder = RUN / "extract" / policy
    folder.mkdir(parents=True, exist_ok=True)
    data, _ = records("screen", policy, partial=True)
    jobs = []
    for idx, variants in list(parents().items())[shard::shards]:
        row = typical(data[key(dict(task=variants[0]["task"], edit=None))])
        assert row["frames"][-2]["page"] == "item_page"
        assert all(instruction(row["task"]) in f["obs"] for f in row["frames"][:-1])
        case = dict(task=row["task"], row=row)
        edits = atoms(variants)
        inputs = [text(case, [])] + [text(case, [e]) for e in edits.values()]
        source = digest([inputs, info, LAYER])
        path = folder / f"{idx}.npz"
        if path.exists():
            with np.load(path) as a:
                assert a["source"].item() == source
            continue
        jobs.append((path, inputs, list(edits), row["repeat"], source))
    if not jobs:
        return
    tok = AutoTokenizer.from_pretrained(info["path"], padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(info["path"], dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, info["adapter"], is_trainable=False).cuda().eval()
    assert model.active_adapters == ["default"] and not any(p.requires_grad for p in model.parameters())
    assert len([n for n, _ in model.named_parameters() if "lora_A" in n]) == 4 * len(base.model.layers)
    cache = []

    def store_last(module, args, output):
        h = output if torch.is_tensor(output) else output[0]
        cache.append(h[:, -1].float())

    hook = base.model.layers[LAYER - 1].register_forward_hook(store_last)
    with torch.inference_mode():
        for path, inputs, names, repeat, source in jobs:
            torch.cuda.synchronize()
            t0 = time.monotonic()
            tokens = tok(inputs, return_tensors="pt", padding=True)
            sizes = tokens["attention_mask"].sum(1).numpy()
            step = max(1, 12288 // int(max(sizes)))
            cache.clear()
            for i in range(0, len(inputs), step):
                batch = {k: v[i : i + step].cuda() for k, v in tokens.items()}
                pos = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
                model(**batch, position_ids=pos, use_cache=False, logits_to_keep=1)
            h = torch.cat(cache)
            d = (h[1:] - h[0]).cpu().numpy()
            elapsed = time.monotonic() - t0
            assert np.isfinite(d).all() and (np.linalg.norm(d, axis=1) > 0).all()
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as file:
                np.savez_compressed(
                    file,
                    directions=d,
                    keys=names,
                    tokens=sizes,
                    repeat=repeat,
                    source=source,
                    seconds=elapsed,
                    adapter=info["adapter_sha256"],
                    layer=LAYER,
                )
            tmp.replace(path)
            print(policy, path.stem, d.shape, sizes.sum(), round(elapsed, 2), flush=True)
    hook.remove()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy", choices=POLICIES)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    extract(args.policy, args.shard, args.shards)
