"""Replay checks, fresh four-way trial continuations and per-task starts."""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

from tgte.envs import EnvPool
from tgte.io import batched, load, save, seed_for
from tgte.policy import Decoder, load_policy
from tgte.reference import nominations
from tgte.rollout import GROUP, ReplayError, Runner, prefix, tokens
from tgte.selection import assess, choose, groups_from, nominate, propose
from tgte.splits import SEED


def probe(runner, grouped, size, folder, arm, refs):
    records = defaultdict(list)
    candidates = []
    t0 = time.monotonic()
    out = folder / arm
    out.mkdir(exist_ok=True, parents=True)
    for k, g in grouped.items():
        nom = propose(g) if arm == "self" else nominate(g, refs[k])
        candidates.extend(nom)
    size_per_call = runner.decoder.batch // GROUP
    rejected = 0
    probe_tokens = 0
    dispatch = []
    for offset, raw in batched(candidates, size_per_call):
        path = out / f"probes/{offset:05}.json.gz"
        if path.exists():
            data = load(path)
            if data["candidates"] != raw:
                raise RuntimeError("Probe manifests changed")
        else:
            before = runner.counts.copy()
            jobs = [dict(c, source=grouped[c["task_id"]][c["source_idx"]]) for c in raw]
            valid = runner.validate(jobs)
            windows = []
            trials = []
            # Recheck each of the four independent restorations. Reject a
            # mismatching prefix before sampling the first token of its batch.
            while valid:
                starts = [prefix(c["source"], c["depth"]) for c in valid]
                try:
                    trials = runner.play(
                        [p for p in starts for _ in range(GROUP)],
                        seed_for(SEED, "probe", size, runner.env.env, offset),
                    )
                    break
                except ReplayError as exc:
                    bad = valid.pop(exc.slot // GROUP)
                    print("Rejected unstable replay", bad["task_id"], bad["position"], flush=True)
            index = {(c["task_id"], c["position"]): i for i, c in enumerate(valid)}
            for c in raw:
                i = index.get((c["task_id"], c["position"]))
                if i is None:
                    result = dict(c, verified=False, useful=False, rejected="replay")
                else:
                    result = assess(c, trials[i * GROUP : (i + 1) * GROUP])
                windows.append(result)
            data = dict(
                candidates=raw,
                evidence=windows,
                probes=trials,
                costs={k: v - before.get(k, 0) for k, v in runner.counts.items()},
            )
            save(path, data)
        for c in data["evidence"]:
            records[c["task_id"]].append(c)
            rejected += "rejected" in c
        probe_tokens += sum(map(tokens, data["probes"]))
        dispatch.append(data["costs"])
        print(
            f"{out} {offset + len(raw)}/{len(candidates)} rejected={rejected} tokens={probe_tokens} "
            f"t={time.monotonic() - t0:.1f} env={runner.env.stats['seconds']:.1f}",
            flush=True,
        )
    decisions = {k: choose(g, records[k]) for k, g in grouped.items()}
    active = {}
    for k, item in decisions.items():
        winner = item["selected"]
        if winner:
            active[k] = prefix(grouped[k][winner["source_idx"]], winner["depth"])
    deferred = [k for k, it in decisions.items() if it["deferred"]]
    save(out / "evidence.json.gz", decisions)
    save(out / "starts.json.gz", dict(starts=active, deferred=deferred))
    total = Counter()
    for d in dispatch:
        total.update(d)
    selected = [d["selected"] for d in decisions.values() if d["selected"]]
    stats = dict(
        arm=arm,
        model=size,
        env=runner.env.env,
        tasks=len(grouped),
        slots=len(candidates),
        probe_episodes=(len(candidates) - rejected) * GROUP,
        rejected=rejected,
        selected=len(active),
        deferred=len(deferred),
        source=Counter(c["reason"] for c in selected),
        immediate=sum(bool(c["immediate_pairs"]) for c in selected),
        new_success=sum(not c["witness"] for c in selected),
        counts=total,
        probe_tokens=probe_tokens,
        elapsed=time.monotonic() - t0,
    )
    save(out / "selection.json", stats)
    print(stats, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["alfworld", "sciworld", "webshop"])
    p.add_argument("size", choices=["4b", "8b"])
    p.add_argument("arm", choices=["self", "reference", "both"])
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    folder = Path(f"runs/{a.size}/{a.env}")
    groups = groups_from(folder / "train")
    arms = ["self", "reference"] if a.arm == "both" else [a.arm]
    refs = nominations(folder / "nominations") if "reference" in arms else None
    with EnvPool(a.env) as env:
        model, tok = load_policy(a.size)
        model.eval()
        d = Decoder(model, tok, batch=a.batch, pages=512 if a.size == "8b" else 660)
        for arm in arms:
            probe(Runner(d, env), groups, a.size, folder, arm, refs)


if __name__ == "__main__":
    main()
