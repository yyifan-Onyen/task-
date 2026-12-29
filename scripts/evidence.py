"""Portable examples and replay diagnostics, without model outputs on holdout tasks."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from tgte.io import load, save
from tgte.rollout import GROUP, prefix, reward, success
from tgte.selection import groups_from
from tgte.study import RUNS

CASES = {
    "alfworld": "train/pick_heat_then_place_in_recep-Potato-None-DiningTable-7/trial_T20190907_030735_362750/game.tw-pddl",
    "sciworld": "boil/11",
    "webshop": "7060",
}


def examples():
    """Fixed descriptive examples from the logged training split only."""
    docs = []
    for env, key in CASES.items():
        folder = RUNS / "4b" / env
        original = groups_from(folder / "train")[key]
        decision = load(folder / "self/evidence.json.gz")[key]
        c = decision["selected"]
        if not c:
            # Regeneration on a different GPU may lead to other selections.
            continue
        takeover = load(folder / "self/starts.json.gz")["starts"][key]
        d = c["depth"]
        assert takeover == prefix(original[c["source_idx"]], d) and takeover["task"]["split"] == "train"
        trials = []
        for path in sorted((folder / "self/probes").glob("*.json.gz")):
            chunk = load(path)
            valid = [x for x in chunk["evidence"] if "rejected" not in x]
            if c in valid:
                j = valid.index(c)
                trials = chunk["probes"][j * GROUP : (j + 1) * GROUP]
                break
        assert list(map(reward, trials)) == c["rewards"]
        assert [t["steps"][d]["action"] for t in trials] == c["first_actions"]
        measured = []
        for t in original:
            same = all(
                s["action"] == r["action"] and s["state"]["obs"] == r["state"]["obs"]
                for s, r in zip(t["steps"][:d], takeover["steps"])
            )
            measured.append(
                dict(
                    reached=same and len(t["steps"]) >= d,
                    success=success(t),
                    reward=reward(t),
                    actions=[s["action"] for s in t["steps"]],
                )
            )
        docs.append(
            dict(
                model="4b",
                arm="self",
                env=env,
                train_id=key,
                initial=takeover["initial"]["obs"],
                decision=c,
                limit=takeover["task"]["limit"],
                remaining=takeover["task"]["limit"] - d,
                prefix=[dict(action=s["action"], observation=s["state"]["obs"]) for s in takeover["steps"]],
                original=measured,
                probes=[
                    dict(
                        success=success(t),
                        reward=reward(t),
                        new_actions=[s["action"] for s in t["steps"][d:]],
                    )
                    for t in trials
                ],
            )
        )
    return docs


def qa(include_starts=True):
    logs = RUNS / "logs"
    output = {"alf_command_equivalence": load(logs / "alf_equivalence.json")}
    for part in ["train", "starts"] if include_starts else ["train"]:
        for env in ("alfworld", "sciworld", "webshop"):
            check = load(logs / f"replay_{env}_{part}_4b-8b.json")
            keys = Counter()
            for item in check["mismatches"]:
                if item["differences"] == ["obs"]:
                    label = (
                        "numbered_menu"
                        if re.search(r"(?m)^\s*[0-9]+:", item["original"]["obs"])
                        else "other_observation"
                    )
                else:
                    label = "other_state"
                keys[label] += 1
            if env != "sciworld":
                assert not keys
            output[f"{env}_{part}"] = dict(
                episodes=sum(check["counts"].values()),
                by_size=check["counts"],
                steps_until_first_difference=check["steps"],
                mismatches=len(check["mismatches"]),
                types=keys,
            )
    for part, suffix, n in [("main", "", 510), ("extended", "_extended", 1579)]:
        errors = load(logs / f"sci_mismatches{suffix}.json")
        output["science_reset_" + part] = dict(tasks=n, repeats=4, mismatches=len(errors))
    if include_starts:
        for env in ("alfworld", "sciworld", "webshop"):
            path = RUNS / "checks" / f"solutions-{env}.json"
            if path.exists():
                record = load(path)
                stat = record["counts"]
                assert stat["episodes"] == output[env + "_starts"]["episodes"] == len(record["details"])
                assert stat["from_probe"] == sum(x["source"] == "probe" for x in record["details"])
                output[env + "_solutions"] = stat
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--no-starts", action="store_true")
    args = parser.parse_args()
    cases = examples()
    result = qa(not args.no_starts)
    save(args.out / "examples.json", cases)
    save(args.out / "simulator_checks.json", result)
    print("saved", len(cases), "training examples and", len(result), "diagnostics")


if __name__ == "__main__":
    main()
