"""Re-run complete stored episodes with the uncached simulator renderers.

Run inside the relevant simulator environment. Only deterministic differences
before the first unequal frame are counted. The larger ScienceWorld check
documents nondeterministic menus and dynamics without modifying episodes.
"""

import argparse
import sys
import time
from collections import Counter
from multiprocessing import Pool

from tgte.io import load, save
from tgte.splits import ROOT

GAME = None


def init(name):
    global GAME
    if name == "alfworld":
        from tgte.alf_cache import install
        from tgte.native import AlfWorld

        # Cache PDDL compilation but never cache grounded commands.
        install()
        GAME = AlfWorld(0, None)
    elif name == "webshop":
        sys.path[:0] = [str(ROOT / "data/webshop_src"), str(ROOT / "data/ws_packages")]
        from web_agent_site.engine import engine

        from tgte.native import WebShop

        render = engine.render_template_string
        server = WebShop.setup()
        engine.render_template_string = render
        GAME = WebShop(0, server)
    else:
        from tgte.native import Science

        GAME = Science(0, None)


def check_one(job):
    size, i, t = job
    initial = GAME.reset(t["task"])
    differences = []
    observed = initial
    idx = 0
    if initial != t["initial"]:
        differences.append("initial")
    else:
        for idx, x in enumerate(t["steps"], 1):
            observed = GAME.step(x["action"])
            if observed != x["state"]:
                differences = [k for k in x["state"] if observed[k] != x["state"][k]]
                break
    row = dict(size=size, i=i, task=t["task"]["id"], steps=idx)
    if differences:
        row.update(
            differences=differences,
            original=t["steps"][idx - 1]["state"] if idx else t["initial"],
            actual=observed,
        )
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("env", choices=["alfworld", "webshop", "sciworld"])
    parser.add_argument("--size", nargs="+", default=["4b", "8b"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--part", choices=["train", "starts"], default="train")
    args = parser.parse_args()
    pairs = []
    for size in args.size:
        folder = ROOT / "runs" / size / args.env
        if args.part == "train":
            ts = [t for f in sorted((folder / "train").glob("*.json.gz")) for t in load(f)]
            assert len(ts) == load(folder / "train/summary.json")["episodes"]
            pairs.extend([(size, i, t) for i, t in enumerate(ts)])
        else:
            for arm in ["self", "reference"]:
                ps = load(folder / arm / "starts.json.gz")["starts"]
                pairs.extend([(size + "-" + arm, i, t) for i, t in enumerate(ps.values())])
    target = ROOT / "runs/logs" / f"replay_{args.env}_{args.part}_{'-'.join(args.size)}.json"
    started = time.monotonic()
    counts = Counter()
    bad = []
    steps = 0
    with Pool(args.workers, initializer=init, initargs=(args.env,)) as p:
        for row in p.imap_unordered(check_one, pairs, chunksize=4):
            counts[row["size"]] += 1
            steps += row["steps"]
            if "differences" in row:
                bad.append(row)
            n = sum(counts.values())
            if n % 100 == 0 or n == len(pairs):
                print(
                    args.env,
                    n,
                    "/",
                    len(pairs),
                    steps,
                    "steps",
                    len(bad),
                    "mismatches",
                    round(time.monotonic() - started, 1),
                    "seconds",
                    flush=True,
                )
    save(
        target,
        dict(
            env=args.env,
            part=args.part,
            counts=counts,
            steps=steps,
            mismatches=sorted(bad, key=lambda r: (r["size"], r["i"])),
        ),
    )
    if args.env != "sciworld" and bad:
        raise RuntimeError(f"{len(bad)} unstable episodes in {target}")


if __name__ == "__main__":
    main()
