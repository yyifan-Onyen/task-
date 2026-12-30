"""Replay selection, audit public witnesses and inspect incomplete trajectories."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from tgte.audit import replay
from tgte.browser import Browser
from tgte.core import K, N, digest, load_spec, read, write
from tgte.link_build import SEED
from tgte.link_pool import OLD, RESULT, RUN
from tgte.linked import money, question, score
from tgte.solve import action
from tgte.study import interval


def original_shard(paths):
    counts = Counter()
    with Browser() as browser:
        for path in paths:
            batch = read(path)
            if all(r["edit"] is not None for r in batch["rows"]):
                continue
            replay(browser, batch)
            rows = [r for r in batch["rows"] if r["edit"] is None]
            counts["episodes"] += len(rows)
            counts["steps"] += sum(len(r["steps"]) for r in rows)
    return counts


def stages():
    yield "pilot"
    for extra in ("relaxed", "limit", "tight"):
        if (RUN / extra / "8b").is_dir() and (RESULT / extra / "summary.json").exists():
            yield extra
    yield "main"


def verify_pool():
    files = sorted(OLD.glob("*.json")) + sorted((RUN / "screen").glob("*.json"))
    with ProcessPoolExecutor(8) as executor:
        counts = sum(executor.map(original_shard, [files[i::8] for i in range(8)]), Counter())
    assert counts["episodes"] == 198 * N
    checks = {}
    with Browser("linktask") as browser:
        for name in stages():
            pool = load_spec(RESULT / name / "frozen.json")
            specs = {v["group"]: v for v in pool["variants"] if v["arm"] == "link"}
            paths = Counter()
            for group in pool["groups"]:
                spec = specs[group["group"]]
                for witness in group["witnesses"]:
                    actions = witness["actions"]
                    frames = browser.send([[0, [spec, None, SEED], actions]])[0]
                    assert len(frames) == len(actions) + 1 and len(actions) <= K * len(spec["tasks"])
                    assert frames[-1]["done"] and digest(frames) == witness["replay_sha256"]
                    assert score(spec, frames) == "success"
                    ordered = []
                    for frame in frames:
                        if frame["purchase"]:
                            ordered.append(frame["purchase"])
                        assert question(spec) in frame["obs"]
                        assert all(
                            p["asin"] in frame["obs"] and money(p["cents"]) in frame["obs"] for p in ordered
                        )
                    assert [p["asin"] for p in ordered] == witness["asins"]
                    assert sum(p["cents"] for p in ordered) == witness["cents"]
                    paths["witnesses"] += 1
                    paths["actions"] += len(actions)
            checks[name] = paths
    result = dict(selection=counts, verified=checks)
    print(result)
    write(RESULT / "verification.json", result)


def no_progress(row):
    """Last three actions identical, with no change in visible state."""
    steps = row["steps"]
    return (
        len(steps) >= 3
        and len({action(s["raw"]) for s in steps[-3:]}) == 1
        and len({f["obs"] for f in row["frames"][-4:]}) == 1
    )


def inspect_run(name, policy):
    out = defaultdict(Counter)
    specs = {(v["group"], v["arm"]): v for v in load_spec(RESULT / name / "frozen.json")["variants"]}
    for path in sorted((RUN / name / policy).glob("*.json")):
        for r in read(path)["rows"]:
            arm = r["spec"]["arm"].split("-")[0]
            c = out[arm]
            c["sessions"] += 1
            c["steps"] += len(r["steps"])
            c["purchases"] += sum(bool(f["purchase"]) for f in r["frames"])
            c[r["result"]] += 1
            if name == "main" and arm != "separate":
                # Hold the trajectory fixed. Only the public price test changes.
                group = r["spec"]["group"]
                rescored = {
                    target: score(specs[group, target], r["frames"]) == "success"
                    for target in ("join", "loose", "link", "split")
                }
                assert rescored[arm] == (r["result"] == "success")
                assert rescored["join"] == rescored["loose"] >= rescored["link"] >= rescored["split"]
                for target, passed in rescored.items():
                    c["passes_" + target] += int(passed)
            if r["result"] == "incomplete":
                if no_progress(r):
                    c["repeated_no_effect"] += 1
                    if r["steps"][-1]["action"] == "click[search]":
                        c["repeated_click_search"] += 1
                    if r["steps"][-1]["action"] == "click[buy now]":
                        c["repeated_buy_now"] += 1
                c["never_bought"] += int(not any(f["purchase"] for f in r["frames"]))
    return dict(out)


def regrade_orders(policies):
    primary = load_spec(RESULT / "main/frozen.json")
    links = {v["group"]: v for v in primary["variants"] if v["arm"] == "link"}
    data = {group: {arm: 0 for arm in ("join", "loose", "split", "link")} for group in links}
    for model in policies:
        for path in sorted((RUN / "main" / model).glob("*.json")):
            for row in read(path)["rows"]:
                spec = row["spec"]
                if len(spec["tasks"]) == 2 and score(links[spec["group"]], row["frames"]) == "success":
                    data[spec["group"]][spec["arm"]] += 1
    deltas = {
        arm: interval([(r[arm] - r["link"]) / (len(policies) * N) for r in data.values()])
        for arm in ("join", "loose", "split")
    }
    write(RESULT / "main/regraded.json", dict(paired_vs_link=deltas, wins_by_group=data))


def inspect():
    for name in stages():
        summary = read(RESULT / name / "summary.json")
        data = {}
        for policy, block in summary["models"].items():
            stats = inspect_run(name, policy)
            assert sum(v["sessions"] for v in stats.values()) == block["cost"]["episodes"]
            for arm, c in stats.items():
                outcomes = block["outcomes"]["separate_items" if arm == "separate" else arm]
                assert all(c[k] == v for k, v in outcomes.items())
            data[policy] = stats
        write(RESULT / name / "navigation.json", data)
        if name == "main":
            regrade_orders(list(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--selection", action="store_true")
    args = p.parse_args()
    if args.selection:
        verify_pool()
    else:
        inspect()
