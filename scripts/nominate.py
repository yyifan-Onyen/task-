"""Run the independent reference selector locally on a single GPU."""

from __future__ import annotations

import argparse
from pathlib import Path

from tgte.hub import model_path
from tgte.reference import select
from tgte.selection import groups_from


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path, help="e.g. runs/4b/webshop")
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    from vllm import LLM

    engine = LLM(
        model=model_path("selector"),
        dtype="half",
        quantization="awq_marlin",
        max_model_len=32768,
        gpu_memory_utilization=0.91,
        tensor_parallel_size=1,
        max_num_seqs=args.batch,
        max_num_batched_tokens=6144,
        enforce_eager=True,
        enable_prefix_caching=True,
        disable_log_stats=True,
        seed=233,
    )
    for folder in args.runs:
        grouped = groups_from(folder / "train")
        if args.limit:
            grouped = dict(list(grouped.items())[: args.limit])
        select(
            engine,
            engine.get_tokenizer(),
            grouped,
            folder / ("nominations" if args.limit is None else "test_nominations"),
            args.batch,
        )


if __name__ == "__main__":
    main()
