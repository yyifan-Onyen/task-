"""List the untouched remainder of the official ScienceWorld test population."""

from __future__ import annotations

import json
import random

from tgte.splits import ROOT, SEED, STEPS, tasks


def main():
    from scienceworld import ScienceWorldEnv

    env = ScienceWorldEnv("", envStepLimit=STEPS["sciworld"])
    all_ids = {}
    try:
        for name in sorted(env.get_task_names()):
            env.load(name, 0, "")
            for v in sorted(env.get_variations_test()):
                all_ids[f"{name}/{v}"] = name
    finally:
        env.close()
    main_ids = {t["id"] for t in tasks("sciworld", "test")}
    other_ids = {t["id"] for p in ["train", "dev"] for t in tasks("sciworld", p)}
    assert main_ids <= set(all_ids) and other_ids.isdisjoint(all_ids)
    remainder = [k for k in all_ids if k not in main_ids]
    random.Random(SEED + 1819).shuffle(remainder)
    records = [
        dict(
            id=k,
            family=all_ids[k],
            env="sciworld",
            limit=STEPS["sciworld"],
            seed=SEED + 510 + i,
            split="extended",
        )
        for i, k in enumerate(remainder, 1)
    ]
    assert len(records) == 1579 and len(main_ids) + len(records) == 1819
    path = ROOT / "configs/splits/sciworld_extended.json"
    content = json.dumps(records, indent=2, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text() != content:
        raise RuntimeError("Unexpected change in the official test IDs")
    path.write_text(content)
    print("official", len(all_ids), "main", len(main_ids), "extended", len(records))


if __name__ == "__main__":
    main()
