"""Offline checks for the local policy and the pinned model snapshots."""

import argparse
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from scripts.download import MODELS
from tgte.hub import model_path
from tgte.identity import file_hash, object_hash
from tgte.io import load
from tgte.splits import ALF_ROOT, tasks
from tgte.study import jobs, protocol


def native_inputs():
    """Content identities, independent of the cache and installation paths."""
    partitions = {}
    for split in ("train", "dev", "test"):
        files = {t["id"]: file_hash(ALF_ROOT / t["id"]) for t in tasks("alfworld", split)}
        partitions[split] = dict(games=len(files), manifest_sha256=object_hash(files))
    code = (
        "from importlib.util import find_spec; from pathlib import Path; "
        "print(Path(find_spec('scienceworld').origin).with_name('scienceworld.jar'))"
    )
    jar = subprocess.check_output(["scripts/env_python.sh", "sciworld", "-c", code], text=True)
    goals = load("data/webshop/goals.json")
    return dict(
        alfworld=partitions,
        scienceworld_jar_sha256=file_hash(jar.strip()),
        webshop=dict(goals=len(goals), ordered_goals_sha256=object_hash(goals)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hash", action="store_true", help="Read all model shards and verify their SHA-256"
    )
    args = parser.parse_args()
    import flash_attn
    import torch
    import trl

    assert trl.__version__ == "1.4.0" and flash_attn.__version__ == "2.8.3"
    assert version("transformers") == "5.5.4" and version("peft") == "0.22.0"
    assert torch.__version__.split("+")[0] == "2.11.0"
    print("Python", sys.version.split()[0], "PyTorch", torch.__version__, "CUDA", torch.version.cuda)
    print("TRL", trl.__version__, "Transformers", version("transformers"), "PEFT", version("peft"))
    for i in range(torch.cuda.device_count()):
        print("GPU", i, torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i).total_memory)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    study = protocol()
    selector = next(j.command[0] for j in jobs(study) if j.stage == "nominate")
    subprocess.run(
        [
            selector,
            "-c",
            'from importlib.metadata import version; v=version("vllm"); print("selector vLLM",v); assert v=="0.22.1"',
        ],
        check=True,
    )
    data = load("configs/model_hashes.json")
    for key in MODELS:
        folder = Path(model_path(key))
        entry = data[key]
        assert MODELS[key] == (entry["name"], entry["revision"])
        for name, expected in entry["files"].items():
            f = folder / name
            assert f.is_file() and f.stat().st_size > 0
            if args.hash or f.suffix != ".safetensors":
                assert file_hash(f) == expected, f
        print(entry["name"], len(entry["files"]), "files")
    assert load("data/webshop/metadata.json") == {"products": 1181430, "goals": 12087, "seed": 233}
    assert Path("data/webshop/index.done").is_file()
    assert native_inputs() == load("configs/native_inputs.json"), "Game data differ from study"
    if args.hash:
        subprocess.run(["sha256sum", "--quiet", "--check", "configs/webshop_data.sha256"], check=True)
    print("Verified 386 PDDL games, ScienceWorld JAR and ordered list of 12,087 shopping goals")


if __name__ == "__main__":
    main()
