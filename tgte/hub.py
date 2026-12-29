"""Resolve exact, local model snapshots without importing the policy runtime."""

import os
from pathlib import Path

from scripts.download import MODELS


def model_path(size: str) -> str:
    name, commit = MODELS[size]
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    path = hub / ("models--" + name.replace("/", "--")) / "snapshots" / commit
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Run scripts/download.py {size} first")
    return str(path)
