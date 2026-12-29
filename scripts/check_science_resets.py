"""Audit identical starts and deterministic restores across JVMs."""

import argparse
import difflib

from tgte.envs import EnvPool
from tgte.io import batched, save
from tgte.splits import tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    parts = ["extended"] if args.extended else ["dev", "train", "test"]
    rows = [t for part in parts for t in tasks("sciworld", part)]
    errors = []
    with EnvPool("sciworld") as env:
        for start, batch in batched(rows, 4):
            commands = [
                (4 * j + i, t, ["inventory", "look around"]) for j, t in enumerate(batch) for i in range(4)
            ]
            out = env.send(commands)
            for i, t, _ in commands:
                base = out[(i // 4) * 4]
                if base != out[i]:
                    for index, (a, b) in enumerate(zip(base, out[i])):
                        if a != b:
                            print(
                                "mismatch",
                                t["id"],
                                index,
                                list(difflib.unified_diff(a["obs"].splitlines(), b["obs"].splitlines()))[
                                    :12
                                ],
                                flush=True,
                            )
                            errors.append([t["id"], index, a, b])
            if start % 80 == 0:
                print(start, env.stats, flush=True)
    suffix = "_extended" if args.extended else ""
    save(f"runs/logs/sci_mismatches{suffix}.json", errors)
    print("checked", len(rows), "tasks, mismatches", len(errors))
    if any(e[1] == 0 for e in errors):
        raise RuntimeError("Initial states differed")


if __name__ == "__main__":
    main()
