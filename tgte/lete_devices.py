"""Targeted cross-device check of the four editors with proposal differences."""

import os

import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

from tgte.core import read, write
from tgte.lete_editor import apply_adapter, batches, encode, load_base, logits, prepare
from tgte.lete_eval import history, root
from tgte.lete_grpo import config, paths
from tgte.lete_pool import W


@torch.no_grad()
def compare():
    base, tok = load_base("4b")
    out = {}
    for run in ("lete0", "lete2", "three", "tau75"):
        c = config("web", "4b", run)
        model = apply_adapter(base, c)
        adapter = get_peft_model_state_dict(model, save_embedding_layers=False)
        weights = load_file(paths(c)[0] / "adapter/adapter_model.safetensors")
        assert set(adapter) == set(weights)
        assert all(torch.equal(v.cpu(), weights[k]) for k, v in adapter.items())
        menus = prepare("web", history("web", "4b", 0)[run], tok, c["tau"])
        for t in range(1, c["tries"] + 1):
            h = history("web", "4b", t - 1)[run]
            previous = read(root("web", "4b") / f"proposals-{t}" / (run + ".json"))["actions"]
            ids = list(h)
            inputs = [encode(tok, menus[i], h[i], True) for i in ids]
            changes = []
            for batch in batches(inputs, 7000):
                scores = logits(model, tok, inputs, batch)
                for k, r in zip(batch, scores, strict=True):
                    i = ids[k]
                    if int(r.argmax()) != previous[i]:
                        changes.append(
                            [i, previous[i], int(r.argmax()), round(float(r.max() - r[previous[i]]), 4)]
                        )
            print(run, t, len(changes), changes[:5], flush=True)
            out[run + str(t)] = changes
        base = model.unload()
    write(W / "gpu-check" / (os.getenv("CUDA_VISIBLE_DEVICES") + ".json"), out)


if __name__ == "__main__":
    compare()
