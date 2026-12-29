"""Per-seed paired estimates on a frozen B pool. Do not select candidates with this module."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from tgte import metrics
from tgte.core import M, N, digest, load_spec, read, sentence, write
from tgte.evolve import METHODS
from tgte.study import groups, interval, key, summary

POLICIES = ("4b", "4b-lora", "8b", "8b-lora")


def null_probability(p, n, m):
    """Two independent unchanged children, a shared parent, conditional on >=1 parent win."""
    pmf = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
    total = 0.0
    for wins in range(m + 1, n + 1):
        one = sum(pmf[1 : wins - m + 1])
        total += pmf[wins] * one * (2 - one)
    return total / sum(pmf[1:]) if p else 0.0


def null_peak(n, m):
    # Local refinement around the best grid point. A numerical estimate for this sampling model.
    grid = np.linspace(0, 1, 1001)
    i = int(np.argmax([null_probability(p, n, m) for p in grid]))
    peak = minimize_scalar(
        lambda p: -null_probability(p, n, m),
        method="bounded",
        bounds=(grid[max(0, i - 1)], grid[min(i + 1, 1000)]),
    )
    return dict(n=n, m=m, p=float(peak.x), rate=float(-peak.fun))


def cost(folder):
    result = {}
    for phase in ("probe", "screen", "null", "eval"):
        for sub in sorted((folder / phase).glob("*/")):
            measured = dict(input_tokens=0, output_tokens=0, episodes=0, gpu_seconds=0.0)
            for f in sub.glob("*.json"):
                batch = read(f)
                measured["gpu_seconds"] += batch["seconds"]
                measured["episodes"] += len(batch["rows"])
                for r in batch["rows"]:
                    for step in r["steps"]:
                        for name in ("input_tokens", "output_tokens"):
                            measured[name] += step[name]
            result[phase + "/" + sub.name] = measured
    menus = [read(f) for f in (folder / "menus").glob("*.json")]
    if menus:
        calls = [call for menu in menus for call in menu["calls"]]
        result["editor/32b"] = dict(
            calls=len(calls),
            input_tokens=sum(x["input_tokens"] for x in calls),
            output_tokens=sum(x["output_tokens"] for x in calls),
            gpu_seconds=sum(x["editor_seconds"] for x in menus),
        )
    return result


def selection(spec):
    result = {}
    for arm in METHODS + tuple(spec.get("legacy", [])):
        if arm not in spec["arms"]:
            continue
        slots = [c for cs in spec["selection"][arm] for c in cs]
        total = 2 * len(spec["tasks"])
        n_pass = sum(c["keep"] for c in slots)
        invalid = total - sum(c["valid"] for c in slots)
        result[arm] = dict(
            slots=total,
            passed=n_pass,
            invalid=invalid,
            empty=total - len(slots),
            Y=n_pass / total,
            I=invalid / total,
            seeds_retained=sum(e is not None for e in spec["arms"][arm]),
        )
    return result


def analyze(folder, out):
    pool = load_spec(folder / "frozen.json")
    tasks, arms = pool["tasks"], pool["arms"]
    policies = pool.get("policies", POLICIES)
    report = dict(
        seeds=len(tasks),
        pool_sha256=digest(pool),
        versions=len(pool["variants"]),
        selection=selection(pool),
        models={},
        contrasts={},
        weights={},
        zero_win_edits=[],
        gate=read(folder / "gate.json"),
        null=[null_peak(4, 1), null_peak(N, M)],
    )
    scores, per_seed, any_success = {}, [], set()
    for model in policies:
        path = folder / "eval" / model
        data = groups(path, pool["variants"], "eval", model)
        meta = [read(f)["model"] for f in path.glob("*.json")]
        assert len({digest(m) for m in meta}) == 1
        report["weights"][model] = {k: v for k, v in meta[0].items() if k not in ("path", "adapter")}
        any_success.update(k for k, rs in data.items() if any(r["ok"] for r in rs))
        if "matched" in pool:
            report.setdefault("matched", {})[model] = metrics.paired(pool, data)
        scores[model] = {}
        maps = {}
        for arm, edits in arms.items():
            maps[arm] = []
            for t, e in zip(tasks, edits, strict=True):
                k = key(dict(task=t, edit=e))
                rs = data[k]
                maps[arm].append(rs)
                wins = sum(r["ok"] for r in rs)
                per_seed.append(
                    dict(
                        model=model,
                        id=t["id"],
                        category=t["category"],
                        arm=arm,
                        edit=sentence(e) if e else "",
                        wins=wins,
                        n=N,
                        timeouts=sum(not r["frames"][-1]["done"] for r in rs),
                    )
                )
            scores[model][arm] = np.array([sum(r["ok"] for r in rs) / N for rs in maps[arm]])
        s = scores[model]
        report["models"][model] = {}
        for arm, version in maps.items():
            rows = [r for rs in version for r in rs]
            result = summary(rows)
            result.update(
                success=interval(s[arm]),
                drop=interval(s["Seed"] - s[arm]),
                net_drop=interval(s["Redundant"] - s[arm]),
            )
            result["failed_orders"] = len(rows) - result["wins"] - result["timeouts"]
            result["timeouts_after_detail"] = sum(
                not r["frames"][-1]["done"]
                and any(
                    f["page"] in ("features", "description", "reviews", "attributes") for f in r["frames"]
                )
                for r in rows
            )
            report["models"][model][arm] = result
        if "decision-evidence" in s:
            for other in ("random", "outcome-only"):
                report["contrasts"][model + " decision-evidence drop minus " + other] = interval(
                    s[other] - s["decision-evidence"]
                )
    if "matched" in pool:
        report["quality"] = metrics.localization(pool, scores, any_success)
        report["contrasts"].update(metrics.contrasts(scores))
        report["joint_zero_sensitivity"] = metrics.sensitivity(pool, scores, report["quality"])
        report["by_seed_mean"] = {
            "all": metrics.joint_scores(pool, scores, policies, report["quality"]),
            "lora": metrics.joint_scores(
                pool, scores, [p for p in policies if p.endswith("-lora")], report["quality"]
            ),
        }
    for size in ("4b", "8b"):
        if size not in scores or size + "-lora" not in scores:
            continue
        for arm in arms:
            report["contrasts"][size + " LoRA minus base " + arm] = interval(
                scores[size + "-lora"][arm] - scores[size][arm]
            )
    for v in pool["variants"]:
        if v["edit"] and key(v) not in any_success:
            report["zero_win_edits"].append(dict(id=v["task"]["id"], edit=v["edit"]))
    report["cost"] = cost(folder)
    if report["selection"]:
        # Identical A versions across methods are screened once. Count shared costs once too.
        accepted = {
            (task["id"], digest(candidate["edit"]))
            for arm in METHODS
            for task, slots in zip(tasks, pool["selection"][arm], strict=True)
            for candidate in slots
            if candidate["keep"]
        }
        phases = [report["cost"][s + "/32b"] for s in ("probe", "screen", "editor")]
        report["distinct_accepted"] = len(accepted)
        if accepted:
            report["cost_per_accepted_edit"] = {
                name: sum(p.get(name, 0) for p in phases) / len(accepted)
                for name in ("input_tokens", "output_tokens", "episodes", "gpu_seconds")
            }
        report["page"] = dict()
        for model in policies:
            data = groups(folder / "eval" / model, pool["variants"], "eval", model)
            buckets = {}
            for v in pool["variants"]:
                if not v["edit"] or v["edit"] == dict(field="max_cents", value=v["task"]["below"] - 1):
                    continue
                page = {
                    "title": "list",
                    "max_cents": "list",
                    "option": "item",
                    "features": "detail",
                    "description": "detail",
                }[v["edit"]["field"]]
                buckets.setdefault(page, []).extend(data[key(v)])
            report["page"][model] = {page: summary(rs) for page, rs in buckets.items()}
    out.mkdir(parents=True, exist_ok=True)
    write(out / "summary.json", report)
    write(out / "frozen.json", read(folder / "frozen.json"))
    with (out / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=per_seed[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(per_seed)
    print(report["selection"])
    for label, table in report["models"].items():
        print(label, {arm: f"{s['wins']}/{s['episodes']}" for arm, s in table.items()})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    analyze(a.folder, a.out)
