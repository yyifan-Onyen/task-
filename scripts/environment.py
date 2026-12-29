"""Portable software and hardware inventory, with no machine-specific credentials or paths."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path

from scripts.preflight import native_inputs
from tgte.identity import file_hash
from tgte.io import load
from tgte.study import jobs, protocol

native_packages = {
    "alfworld": ["alfworld", "textworld", "fast-downward-textworld", "numpy", "gym", "torch", "spacy"],
    "sciworld": ["scienceworld", "py4j"],
    "webshop": [
        "gym",
        "pyserini",
        "faiss",
        "pyjnius",
        "numpy",
        "beautifulsoup4",
        "spacy",
        "pydantic",
        "typing-extensions",
    ],
}
policy_packages = [
    "torch",
    "flash-attn",
    "trl",
    "transformers",
    "tokenizers",
    "peft",
    "datasets",
    "huggingface-hub",
    "accelerate",
    "safetensors",
    "scipy",
    "numpy",
]
selector_packages = [
    "vllm",
    "torch",
    "transformers",
    "numpy",
    "opencv-python-headless",
    "nvidia-cutlass-dsl",
]


def versions(cmd, packages):
    code = (
        "import sys, json, platform; from importlib.metadata import version; "
        "print(json.dumps(dict(python=platform.python_version(),packages={p:version(p) for p in sys.argv[1:]})))"
    )
    return json.loads(subprocess.check_output([*cmd, "-c", code, *packages], text=True))


def collect():
    installed = {}
    for env, packages in native_packages.items():
        cmd = ["scripts/env_python.sh", env]
        installed[env] = versions(cmd, packages)
        if env != "alfworld":
            code = (
                "import os,subprocess; "
                "p=subprocess.run([os.environ['JAVA_HOME']+'/bin/java','-version'],capture_output=True,check=True); "
                "print(next(l for l in p.stderr.decode().splitlines() if 'version' in l))"
            )
            installed[env]["java"] = subprocess.check_output([*cmd, "-c", code], text=True).strip()
    selector = next(j.command[0] for j in jobs(protocol()) if j.stage == "nominate")
    cuda = subprocess.check_output(
        [sys.executable, "-c", "import torch; print(torch.version.cuda)"], text=True
    )
    physical = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    hardware = [
        dict(index=int(i), name=n, memory_mib=int(ram), capability=cap, driver=driver)
        for i, n, ram, cap, driver in csv.reader(physical.splitlines(), skipinitialspace=True)
    ]
    identified = native_inputs()
    assert identified == load("configs/native_inputs.json")
    return dict(
        platform=platform.system() + " " + platform.machine(),
        devices=hardware,
        training=versions([sys.executable], policy_packages),
        torch_cuda=cuda.strip(),
        selector=versions([selector], selector_packages),
        simulators=installed,
        inputs=identified,
        manifests={p.name: file_hash(p) for p in sorted(Path("configs").glob("*.sha256"))},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--verify", type=Path)
    opt = p.parse_args()
    inventory = collect()
    if opt.verify:
        assert inventory == load(opt.verify)
        print("Software, GPU and input inventories agree")
    report = json.dumps(inventory, indent=2, ensure_ascii=False) + "\n"
    if opt.out:
        opt.out.parent.mkdir(parents=True, exist_ok=True)
        opt.out.write_text(report)
    elif not opt.verify:
        print(report, end="")
