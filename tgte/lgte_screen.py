"""Reconstitute the 338 original instructions without consulting LoRA outcomes."""

from pathlib import Path

from tgte.core import digest, read, write

RUN = Path("runs/lgte")
RESULT = Path("results/lgte")
POLICIES = ("4b-lora", "8b-lora")
SEED = 20261230


def build():
    tasks = [
        r["task"]
        for file in ("selection-extra", "extension-selection")
        for r in read(f"runs/linktask/{file}.json")
        if r["wins"] >= 5 and r["prices"] >= 2
    ]
    assert len({t["id"] for t in tasks}) == len(tasks) == 338
    assert not {t["id"] for t in tasks}.intersection(read("configs/expanded.json"))
    tasks.sort(key=lambda t: digest([SEED, "pool", t["id"]]))
    spec = dict(variants=[dict(task=t, edit=None) for t in tasks])
    write(RESULT / "screen.json", dict(**spec, sha256=digest(spec)))


if __name__ == "__main__":
    build()
