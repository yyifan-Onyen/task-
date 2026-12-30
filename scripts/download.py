"""Populate the HF cache with pinned weights and the full WebShop catalog."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = {
    "granite": ("ibm-granite/granite-3.3-8b-instruct", "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"),
    "4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "selector": ("Qwen/Qwen3-32B-AWQ", "0499c3ac83fdef8810b907a23894ba91e95eddd8"),
}
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("targets", nargs="+", choices=[*MODELS, "webshop"])
    for target in p.parse_args().targets:
        if target == "webshop":
            directory = Path("data/catalog")
            snapshot_download(
                "HongbangYuan/webshop",
                repo_type="dataset",
                revision="0129d4a81dbdb827e76afd20a1e2c38b61098613",
                allow_patterns="*.json",
                local_dir=directory,
            )
        else:
            name, sha = MODELS[target]
            print(snapshot_download(name, revision=sha, max_workers=5))
