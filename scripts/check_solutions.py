"""Independently replay one complete successful route for every selected start.

If the start came from failure, take the earliest successful probe as its proof.
No sampled suffix is shown to the model. This script uses no model at all.
"""

import argparse
from collections import Counter
from multiprocessing import Pool

from scripts import replay_check
from scripts.recheck_evaluation import reissue
from tgte.io import load, save
from tgte.rollout import GROUP, prefix, success
from tgte.selection import groups_from
from tgte.splits import ROOT


def routes(folder, arm):
    original = groups_from(folder / "train")
    selected = load(folder / arm / "starts.json.gz")["starts"]
    choices = load(folder / arm / "evidence.json.gz")
    recovered = {}
    for path in sorted((folder / arm / "probes").glob("*.json.gz")):
        batch = load(path)
        proposals = [e for e in batch["evidence"] if "rejected" not in e]
        for j, c in enumerate(proposals):
            k = c["task_id"]
            if not c["witness"] and choices[k]["selected"] == c:
                recovered[k] = next(t for t in batch["probes"][j * GROUP : (j + 1) * GROUP] if success(t))
    for k, chosen in selected.items():
        c = choices[k]["selected"]
        t = original[k][c["source_idx"]] if c["witness"] else recovered[k]
        assert success(t) and t["task"]["split"] == "train" and prefix(t, c["depth"]) == chosen
        yield (
            dict(t, start=0),
            dict(
                model=folder.parent.name,
                arm=arm,
                depth=c["depth"],
                source="original" if c["witness"] else "probe",
            ),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("env", choices=["alfworld", "sciworld", "webshop"])
    parser.add_argument("--workers", type=int, default=5)
    opts = parser.parse_args()
    pairs = [
        p
        for m in ("4b", "8b")
        for a in ("self", "reference")
        for p in routes(ROOT / "runs" / m / opts.env, a)
    ]
    totals = Counter()
    details = []
    with Pool(opts.workers, initializer=replay_check.init, initargs=(opts.env,)) as pool:
        results = pool.imap(reissue, [p[0] for p in pairs], chunksize=2)
        for (_, meta), x in zip(pairs, results):
            first = x["first_difference"]
            totals.update(
                episodes=1,
                from_probe=int(meta["source"] == "probe"),
                actions=x["replay_steps"],
                changed=int(bool(first)),
                prefix_changed=int(0 < first <= meta["depth"]),
                lost_success=x["success_changed"],
            )
            details.append(dict(**meta, **x))
    assert len(details) == len(pairs)
    record = dict(env=opts.env, counts=totals, details=details)
    save(ROOT / "runs/checks" / f"solutions-{opts.env}.json", record)
    print(opts.env, dict(totals))
    if opts.env != "sciworld" and totals["changed"]:
        raise RuntimeError("Unexpected difference in a deterministic environment")


if __name__ == "__main__":
    main()
