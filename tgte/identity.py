"""Small content identities for sampling, checkpointing and offline audits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def object_hash(obj):
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(s.encode()).hexdigest()


def state_digest(state):
    import torch

    h = hashlib.sha256()
    for k, p in sorted(state.items()):
        h.update(k.encode())
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def saved_adapter(path):
    from safetensors.torch import load_file

    return state_digest(load_file(Path(path) / "adapter_model.safetensors", device="cpu"))


def sample_identity(env, size, split, items, seed, batch, group, temp, adapter_digest=None):
    from scripts.download import MODELS
    from tgte.rollout import INSTRUCTIONS, MAX_ACTION

    repo, revision = MODELS[size]
    return dict(
        env=env,
        size=size,
        split=split,
        tasks_sha256=object_hash(items),
        seed=seed,
        batch=batch,
        group=group,
        temperature=temp,
        model=repo,
        revision=revision,
        adapter=adapter_digest,
        system_sha256=object_hash(INSTRUCTIONS[env]),
        action_limit=MAX_ACTION[env],
    )
