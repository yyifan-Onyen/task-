"""Check the frozen design, calculate paired confidence intervals and export scores."""

import argparse
import csv
import hashlib
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tgte.browser import Browser
from tgte.core import TEMPERATURE, N, digest, load_spec, read, write
from tgte.link_pool import RESULT, RUN
from tgte.link_run import SYSTEM, jobs_for
from tgte.linked import question, score
from tgte.solve import BROWSING, action
from tgte.study import interval


def replay(files):
    counts = Counter()
    with Browser("linktask") as browser:
        for path in files:
            deadline = time.monotonic() + 3600
            while not path.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(path)
                time.sleep(2)
            rows = read(path)["rows"]
            commands = [
                [i, [r["spec"], None, r["seed"]], [s["action"] for s in r["steps"]]]
                for i, r in enumerate(rows)
            ]
            for r, frames in zip(rows, browser.send(commands), strict=True):
                if frames != r["frames"]:
                    raise ValueError(f"Native replay mismatch at {path}, seed {r['seed']}")
                counts["episodes"] += 1
                counts["steps"] += len(frames) - 1
                counts["purchases"] += sum(bool(f["purchase"]) for f in frames)
    return counts


def audit(name, policies, workers, stream=False):
    if stream:
        pool = load_spec(RESULT / name / "frozen.json")
        files = [
            RUN / name / p / f"{start:05}.json"
            for start in range(0, len(pool["variants"]) * N, 40)
            for p in policies
        ]
    else:
        files = sorted(f for p in policies for f in (RUN / name / p).glob("*.json"))
    if not files:
        raise ValueError("No trajectories")
    with ProcessPoolExecutor(workers) as executor:
        counts = sum(
            executor.map(replay, [files[i::workers] for i in range(min(workers, len(files)))]), Counter()
        )
    hashes = {str(f.relative_to(RUN)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    result = dict(replayed=counts, batches=len(files), files_sha256=digest(hashes))
    write(RESULT / name / "replay.json", result)
    print(result)


def collect(pool, policy, only=None):
    expected = {
        (j["spec"]["group"], j["spec"]["arm"], j["repeat"]): j for j in jobs_for(pool, policy, only)
    }
    records = defaultdict(Counter)
    cost = Counter()
    model = None
    for path in sorted((RUN / pool["name"] / policy).glob("*.json")):
        batch = read(path)
        if model is None:
            model = batch["model"]
        assert batch["phase"] == pool["name"] and batch["model"] == model and model["policy"] == policy
        chunk = []
        cost["seconds"] += batch["seconds"]
        for r in batch["rows"]:
            spec = r["spec"]
            task = (spec["group"], spec["arm"])
            job = expected.pop((*task, r["repeat"]))
            assert all(r[k] == v for k, v in job.items())
            chunk.append(job)
            frames, steps = r["frames"], r["steps"]
            assert 0 < len(steps) <= job["limit"] and len(frames) == len(steps) + 1
            assert not any(f["done"] for f in frames[:-1])
            assert frames[-1]["done"] or len(steps) == job["limit"]
            assert all(question(spec) in f["obs"] for f in frames)
            assert score(spec, frames) == r["result"]
            for turn, s in enumerate(steps):
                assert s["action"] == action(s["raw"])
                assert s["seed"] == int(digest([r["seed"], turn])[:8], 16)
                for k in ("input_tokens", "output_tokens"):
                    cost[k] += s[k]
            cost["episodes"] += 1
            cost["steps"] += len(steps)
            records[task][r["result"]] += 1
        assert batch["key"] == digest([model, TEMPERATURE, SYSTEM, BROWSING, chunk])
    if expected:
        raise ValueError(f"Missing {len(expected)} episodes for {policy}")
    return records, cost, model


def decision(delta, solved, size, level):
    if solved * 2 <= size:
        return {"1/4": "loosen", "1/8": "limit"}.get(level, "stop_floor")
    if delta["ci95"][0] > 0:
        return "main"
    return "stop_close" if level == "1/2" else "tighten"


def paired(rates, joint_zero):
    diffs = {}
    for a, b in [("separate", "join"), ("join", "link"), ("loose", "link"), ("split", "link")]:
        if a not in rates or b not in rates:
            continue
        d = rates[a] - rates[b]
        diffs[a + "-" + b] = interval(d)
        if b == "link":
            diffs[a + "-" + b + "-zero-adjusted"] = interval(np.where(joint_zero, 0, d))
    return diffs


def summarize(name, policies, base=None):
    pool = load_spec(RESULT / name / "frozen.json")
    groups = [g["group"] for g in pool["groups"]]
    report = dict(name=name, groups=len(groups), level=pool["level"], models={}, controls_from=base)
    results, scores = {}, []
    for policy in policies:
        rows, cost, model = collect(pool, policy, "link" if base else None)
        if base:
            parent = load_spec(RESULT / base / "frozen.json")
            assert [v for v in parent["variants"] if v["arm"] != "link"] == [
                v for v in pool["variants"] if v["arm"] != "link"
            ]
            prior, _, previous_model = collect(parent, policy)
            assert previous_model == model
            rows.update({k: v for k, v in prior.items() if k[1] != "link"})
        by_arm = defaultdict(Counter)
        rates = defaultdict(list)
        for group in groups:
            separate = []
            for v in pool["variants"]:
                if v["group"] != group:
                    continue
                arm = v["arm"]
                c = rows[group, arm]
                assert sum(c.values()) == N
                scores.append(
                    dict(
                        policy=policy,
                        group=group,
                        arm=arm,
                        **{
                            k: c[k]
                            for k in (
                                "success",
                                "wrong_item",
                                "incomplete",
                                "over_total",
                                "over_item_cap",
                                "not_cheaper",
                            )
                        },
                    )
                )
                if arm.startswith("separate-"):
                    separate.append(c["success"] / N)
                    by_arm["separate_items"].update(c)
                else:
                    rates[arm].append(c["success"] / N)
                    by_arm[arm].update(c)
            if separate:
                rates["separate"].append(math.prod(separate))
        results[policy] = {a: np.asarray(x) for a, x in rates.items()}
        report["models"][policy] = dict(
            model={k: v for k, v in model.items() if k not in ("path", "adapter")},
            cost=cost,
            outcomes=by_arm,
            rates={a: float(x.mean()) for a, x in results[policy].items()},
            difficulty={
                a: dict(
                    zero=int(sum(x == 0)), partial=int(sum((x > 0) & (x < 1))), perfect=int(sum(x == 1))
                )
                for a, x in results[policy].items()
                if a != "separate"
            },
        )
    avg = {a: np.mean([r[a] for r in results.values()], axis=0) for a in results[policies[0]]}
    zero = avg["link"] == 0
    report["all_zero"] = [g for g, z in zip(groups, zero) if z]
    report["mean_rates"] = {a: float(x.mean()) for a, x in avg.items()}
    report["mean_differences"] = paired(avg, zero)
    for policy, rates in results.items():
        report["models"][policy]["differences"] = paired(rates, zero)
    if policies == ["8b"]:
        report["decision"] = decision(
            report["mean_differences"]["join-link"], len(groups) - sum(zero), len(groups), pool["level"]
        )
    write(RESULT / name / "summary.json", report)
    with (RESULT / name / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    print(
        name,
        report["mean_rates"],
        report["mean_differences"],
        "all zero",
        sum(zero),
        report.get("decision"),
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("policies", nargs="+")
    p.add_argument("--base")
    p.add_argument("--audit", type=int)
    p.add_argument("--stream", action="store_true", help="Replay full 40-episode batches during inference")
    args = p.parse_args()
    if args.stream:
        if not args.audit or args.base:
            p.error("Streaming needs --audit and a complete experiment")
        audit(args.name, args.policies, args.audit, True)
    summarize(args.name, args.policies, args.base)
    if args.audit and not args.stream:
        audit(args.name, args.policies, args.audit)
