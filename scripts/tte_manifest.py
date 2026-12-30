"""Verify local snapshots against HF object hashes without republishing the weights."""

import hashlib
from importlib.metadata import version

from scripts.tte_models import MODELS, model_path
from tgte.core import read, write
from tgte.tte_pool import R
from tgte.tte_run import BROWSING, HOUSE, SETTINGS, SYSTEM


def manifest(alias):
    name, commit = MODELS[alias]
    path = model_path(alias)
    files = sorted(set(read(path / "model.safetensors.index.json")["weight_map"].values()))
    hashes = {}
    nbytes = 0
    for file in files:
        p = path / file
        with p.open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
        if p.is_symlink() and len(p.readlink().name) == 64:
            assert h == p.readlink().name
        hashes[file] = h
        nbytes += p.stat().st_size
    for file in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    ):
        if (path / file).exists():
            hashes[file] = hashlib.sha256((path / file).read_bytes()).hexdigest()
    print(alias, commit, nbytes)
    return dict(name=name, revision=commit, weights_bytes=nbytes, sha256=hashes)


if __name__ == "__main__":
    packages = [
        "torch",
        "vllm",
        "transformers",
        "tokenizers",
        "scikit-learn",
        "scipy",
        "numpy",
        "huggingface_hub",
        "safetensors",
    ]
    write(
        R / "manifest.json",
        dict(
            models={a: manifest(a) for a in MODELS},
            software={p: version(p) for p in packages},
            settings=SETTINGS,
            web_system=SYSTEM + BROWSING,
            alf_system=HOUSE,
        ),
    )
