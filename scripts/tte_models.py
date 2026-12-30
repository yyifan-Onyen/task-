"""Revisions of the six frozen chat policies used in TTE."""

import argparse
import os
from pathlib import Path

from scripts.download import MODELS as CACHED

MODELS = {
    "q4": CACHED["4b"],
    "q8": CACHED["8b"],
    "l3": ("unsloth/Llama-3.2-3B-Instruct", "006f5dcd1393c3add266de40994ba96225e9689d"),
    "l8": ("unsloth/Llama-3.1-8B-Instruct", "4699cc75b550f9c6f3173fb80f4703b62d946aa5"),
    "g4": ("unsloth/gemma-3-4b-it", "bf46152c47f5dd20b896357cb51abc4c03b8ee8c"),
    "g12": ("unsloth/gemma-3-12b-it", "9478e665381f42974aa06177b019352fb6291876"),
}


def model_path(alias):
    name, commit = MODELS[alias]
    home = Path(os.environ.get("HF_HOME", "/workspace/.hf_home"))
    return home / "hub" / ("models--" + name.replace("/", "--")) / "snapshots" / commit


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*", default=list(MODELS))
    for alias in p.parse_args().models:
        name, commit = MODELS[alias]
        print(alias, name, flush=True)
        print(snapshot_download(name, revision=commit, max_workers=4), flush=True)
