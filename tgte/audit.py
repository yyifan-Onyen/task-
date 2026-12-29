"""Reissue logged actions to fresh simulator instances. Requires the local WebShop data, no GPU."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tgte.browser import Browser
from tgte.core import K, digest, passes, read, write
from tgte.solve import action, outcome


def replay(browser, batch):
    commands = []
    for i, r in enumerate(batch["rows"]):
        steps = r["steps"]
        assert 0 < len(steps) <= K
        for turn, s in enumerate(steps):
            assert s["action"] == action(s["raw"])
            assert s["seed"] == int(digest([r["seed"], turn])[:8], 16)
        commands.append([i, [r["task"], r["edit"], r["seed"]], [s["action"] for s in steps]])
    histories = browser.send(commands)
    for r, frames in zip(batch["rows"], histories, strict=True):
        if frames != r["frames"]:
            raise ValueError(f"Native trace mismatch at {r['task']['id']}, repeat {r['repeat']}")
        last = frames[-1]
        assert last["done"] or len(r["steps"]) == K
        assert last["native"] == r["native"]
        assert passes(r["task"], outcome(last), r["edit"]) == r["ok"]


def audit_shard(paths):
    counts = Counter()
    with Browser() as browser:
        for path in paths:
            batch = read(path)
            if path.parent.name == "menus":
                for option in batch["options"]:
                    if not option["valid"]:
                        continue
                    assert 0 < option["q"] <= 1 and len(option["actions"]) <= K
                    frames = browser.send([[0, [batch["task"], option["edit"], 233], option["actions"]]])[0]
                    assert digest(frames) == option["replay_sha256"]
                    assert passes(batch["task"], outcome(frames[-1]), option["edit"])
                    counts["witnesses"] += 1
                continue
            replay(browser, batch)
            counts[batch["phase"]] += len(batch["rows"])
            counts["steps"] += sum(len(r["steps"]) for r in batch["rows"])
    return counts


def audit(folder, workers):
    files = sorted(f for phase in ("probe", "screen", "eval") for f in (folder / phase).glob("*/*.json"))
    files.extend(sorted((folder / "menus").glob("*.json")))
    if not files:
        raise ValueError("No rollouts")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        counts = sum(pool.map(audit_shard, [files[i::workers] for i in range(workers)]), Counter())
    hashes = {str(f.relative_to(folder)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    return dict(replayed=counts, batches=len(files), files_sha256=digest(hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    result = audit(a.folder, a.workers)
    write(a.out / "replay.json", result)
    print(result)
