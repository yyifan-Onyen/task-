"""Publish update and trajectory counts without replay files or model dependencies."""

from __future__ import annotations

import argparse
from pathlib import Path

from tgte.exposure import KEY, episode_ledger, exposure_summary, update_ledger
from tgte.identity import file_hash
from tgte.io import load, save
from tgte.metrics import csv_file
from tgte.study import ROOT, RUNS


def adapters(root, runs):
    for r in runs:
        directory = root / r["model"] / r["env"] / r["arm"] / ("seed-" + str(r["seed"]))
        location = directory / "adapter"
        weights = location / "adapter_model.safetensors"
        config = location / "adapter_config.json"
        base, revision = load(directory / "identity.json")["model"]
        properties = load(config)
        assert properties["r"] == 16 and properties["lora_alpha"] == 32
        assert set(properties["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj"}
        yield dict(
            **{k: r[k] for k in KEY},
            base_model=base,
            revision=revision,
            path=location.relative_to(ROOT).as_posix(),
            trained_parameters=r["trained_parameters"],
            bytes=weights.stat().st_size,
            init_digest=r["initial_adapter"],
            state_digest=r["final_adapter"],
            weights_sha256=file_hash(weights),
            config_sha256=file_hash(config),
        )


def ledgers(directory, *, starts=None, expected=54):
    data = load(directory / "summary.json")
    runs = data["training"]
    assert load(directory / "audit.json")["full"] and len(runs) == expected
    csv_file(directory / "adapter_index.csv", adapters(RUNS, runs))
    csv_file(directory / "updates.csv.gz", update_ledger(RUNS, runs))
    print("Validated checkpoint metadata and collected all update events", flush=True)
    csv_file(directory / "train_episodes.csv.gz", episode_ledger(RUNS, runs))
    print("Computed exact training encounters", flush=True)
    records = list(exposure_summary(directory, starts=starts))
    assert len(records) == expected * 2 * 3 * 3
    csv_file(directory / "exposure.csv", records)
    save(directory / "exposure.json", records)
    print("Saved", len(records), "training summaries", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    ledgers(args.results)
