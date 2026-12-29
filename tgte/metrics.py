"""Secondary estimates on the already frozen expanded pool. Unit of resampling is a seed."""

from collections import Counter

import numpy as np

from tgte.core import N, digest
from tgte.study import depth, interval, key, summary


def paired(pool, data):
    tasks = {t["id"]: t for t in pool["tasks"]}
    observations = []
    rows = {"list": [], "detail": []}
    differences = []
    for pair in pool["matched"]["matches"]:
        t = tasks[pair["id"]]
        record = dict(id=t["id"], qualified=len(pair["eligible"]))
        for page, side in (("list", "left"), ("detail", "right")):
            edit = pair[side]["edit"]
            rs = data[key(dict(task=t, edit=edit))]
            record[page] = dict(
                edit=edit,
                wins=sum(r["ok"] for r in rs),
                timeouts=sum(not r["frames"][-1]["done"] for r in rs),
                mean_steps=sum(len(r["steps"]) for r in rs) / N,
                viewed_detail=sum(depth(r)["detail"] > 0 for r in rs),
            )
            rows[page].extend(rs)
        observations.append(record)
        differences.append((record["list"]["wins"] - record["detail"]["wins"]) / N)
    return dict(
        pairs=len(observations),
        list_minus_detail=interval(differences),
        more_list_wins=sum(d > 0 for d in differences),
        ties=differences.count(0),
        both_zero=sum(rec["list"]["wins"] == rec["detail"]["wins"] == 0 for rec in observations),
        by_seed=observations,
        **{page: summary(rs) for page, rs in rows.items()},
    )


def localization(pool, scores, any_success):
    tasks = pool["tasks"]
    arms = pool["arms"]
    result = {}
    for arm, edits in arms.items():
        if arm in ("Seed", "Redundant"):
            continue
        changed = np.array([e is not None for e in edits])
        joint_zero = np.array(
            [
                e is not None and (t["id"], digest(e)) not in any_success
                for t, e in zip(tasks, edits, strict=True)
            ]
        )
        metrics = {}
        for policy, model in scores.items():
            drops = model["Seed"] - model[arm]
            # Keep all seeds, conservatively assign no credit to a version with zero
            # successes across *all* B policies. This is not a new screening step.
            metrics[policy] = dict(
                zero_when_edited=int(np.sum(changed & (model[arm] == 0))),
                drop_without_joint_zeros=interval(np.where(joint_zero, 0.0, drops)),
            )
        result[arm] = dict(
            edited=int(sum(changed)),
            fields=Counter(e["field"] for e in edits if e),
            all_B_zero_ids=[t["id"] for t, flag in zip(tasks, joint_zero, strict=True) if flag],
            metrics=metrics,
        )
    return result


def contrasts(scores):
    """Positive = the first method made tasks harder, on the same set of seeds."""
    comparisons = [
        ("decision-evidence", other)
        for other in ("always-detail", "no-cost", "cost-only", "success-only", "trajectory")
    ]
    comparisons.extend(
        [
            ("trajectory", "outcome-only"),
            ("TGTE w/o rules", "Free-edit"),
            ("TGTE w/o rules", "Outcome-only"),
            ("TGTE w/o rules", "Text-only"),
            ("TGTE w/o rules", "legacy-TGTE w/o rules"),
        ]
    )
    return {
        f"{model} {left} drop minus {right}": interval(s[right] - s[left])
        for model, s in scores.items()
        for left, right in comparisons
    }


def joint_scores(pool, scores, models, quality):
    # Average within seed first. Four models on the same seed do not give four
    # independent observations.
    combined = {a: np.mean([scores[m][a] for m in models], axis=0) for a in pool["arms"]}
    return dict(
        drop={a: interval(combined["Seed"] - y) for a, y in combined.items()},
        net_drop={a: interval(combined["Redundant"] - y) for a, y in combined.items()},
        decision_minus={
            a: interval(combined[a] - combined["decision-evidence"])
            for a in (
                "random",
                "outcome-only",
                "trajectory",
                "always-detail",
                "cost-only",
                "success-only",
                "no-cost",
            )
        },
        trajectory_minus_outcome=interval(combined["outcome-only"] - combined["trajectory"]),
        no_joint_zero_credit=sensitivity(pool, {"combined": combined}, quality)["combined"],
    )


def sensitivity(pool, scores, quality):
    """Descriptive check for edits that defeated every B model, with the original denominator."""
    ids = [t["id"] for t in pool["tasks"]]
    result = {}
    for model, rates in scores.items():
        adjusted = {
            arm: np.where(np.isin(ids, info["all_B_zero_ids"]), rates["Seed"], rates[arm])
            for arm, info in quality.items()
        }
        result[model] = {
            arm: interval(adjusted[arm] - adjusted["decision-evidence"])
            for arm in ("random", "outcome-only", "trajectory", "always-detail")
        }
    return result
