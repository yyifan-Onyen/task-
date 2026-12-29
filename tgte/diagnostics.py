"""Measure the shared-parent null and how much the probe can actually change rank."""

import argparse
from collections import Counter
from pathlib import Path

from tgte.core import M, N, digest, load_spec, read, write
from tgte.evolve import LOCAL, to_screen
from tgte.expanded import EXTRA
from tgte.study import depth, groups, interval, key, original, screen


def empirical_null(parent, child1, child2, n, m):
    rows = []
    for k in child1:
        a, b, c = (sum(r["ok"] for r in data[k][:n]) for data in (parent, child1, child2))
        rows.append(dict(id=k[0], parent=a, probe=b, null=c, passed=screen(a, b, m) or screen(a, c, m)))
    eligible = [r["passed"] for r in rows if r["parent"]]
    return dict(
        n=n,
        m=m,
        eligible=len(eligible),
        false_positives=sum(eligible),
        rate=interval(eligible) if eligible else None,
        by_seed=rows,
    )


def analyze(folder, out):
    pool = load_spec(folder / "frozen.json")
    tasks = pool["tasks"]
    menus = [read(folder / "menus" / (t["id"] + ".json")) for t in tasks]
    probe = groups(folder / "probe/32b", original(tasks), "probe", "32b")
    null = groups(folder / "null/32b", original(tasks), "null", "32b")
    variants = [v for menu in menus for v in to_screen(menu)]
    parent = groups(folder / "screen/32b", variants, "screen", "32b")
    options = [c for m in menus for c in m["options"]]
    by_seed = []
    for i_task, menu in enumerate(menus):
        t = menu["task"]
        rows = probe[key(dict(task=t, edit=None))]
        assert digest(rows) == menu["source"]
        wins = [r for r in rows if r["ok"]]
        valid = [o for o in menu["options"] if o["valid"]]
        positions = {
            arm: [menu["options"][i]["edit"] for i in menu["selected"][arm]] for arm in LOCAL + EXTRA
        }
        edit = pool["arms"]["always-detail"][i_task]
        positions["always-detail"] = [edit] if edit else []
        by_seed.append(
            dict(
                id=t["id"],
                wins=len(wins),
                shallow=sum(depth(r)["shallow"] for r in wins),
                detail=sum(depth(r)["detail"] > 0 for r in wins),
                valid=len(valid),
                fields=sorted({o["edit"]["field"] for o in valid}),
                choices=positions,
            )
        )
    stats = dict(
        versions_screened=len(variants),
        menu_entries=len(options),
        verified=sum(o["valid"] for o in options),
        menu_outcomes=Counter(o.get("reason", "valid") for o in options),
        seeds_with_choices=sum(bool(x["valid"]) for x in by_seed),
        seeds_with_mixed_successes=sum(bool(x["shallow"] and x["detail"]) for x in by_seed),
        differ_from_decision={
            a: sum(x["choices"][a] != x["choices"]["decision-evidence"] for x in by_seed)
            for a in LOCAL + EXTRA + ("always-detail",)
            if a != "decision-evidence"
        },
        empirical_null=[empirical_null(parent, probe, null, n, m) for n, m in [(4, 1), (N, M)]],
        by_seed=by_seed,
    )
    before, after = stats["empirical_null"]
    old, new = [{r["id"]: int(r["passed"]) for r in x["by_seed"] if r["parent"]} for x in (before, after)]
    shared = sorted(set(old) & set(new))
    stats["common_null"] = dict(
        eligible=len(shared),
        old=sum(old[k] for k in shared),
        calibrated=sum(new[k] for k in shared),
        old_minus_calibrated=interval([old[k] - new[k] for k in shared]),
    )
    write(out / "diagnostics.json", stats)
    print({k: v for k, v in stats.items() if k not in ("by_seed", "empirical_null")})
    print([(a["false_positives"], a["eligible"]) for a in stats["empirical_null"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    analyze(a.folder, a.out)
