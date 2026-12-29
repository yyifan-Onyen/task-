"""Freeze the replication study with the same menu and nested 4/8-attempt screens."""

import argparse
from pathlib import Path

from tgte.core import M, N, contains, digest, product, read, seeds
from tgte.evolve import LOCAL, METHODS, select_arms, to_screen
from tgte.expanded import CONFIG, EXTRA
from tgte.study import groups, key, original, save_spec

POLICIES = ("4b", "4b-lora", "8b", "8b-lora")


def always_detail(options):
    """No trajectory input. Reject phrases already visible in a qualifying search title."""
    return [
        i
        for i, o in enumerate(options)
        if o["valid"]
        and o["edit"]["field"] in ("features", "description")
        and not any(contains(product(a)["Title"], o["edit"]["value"]) for a in o["eligible_in_search"])
    ][:1]


def freeze(folder):
    tasks = seeds(CONFIG)
    proposals = [read(folder / "menus" / (t["id"] + ".json")) for t in tasks]
    for proposal in proposals:
        proposal["selected"]["always-detail"] = always_detail(proposal["options"])
    probe = groups(folder / "probe/32b", original(tasks), "probe", "32b")
    screen = [v for p in proposals for v in to_screen(p)]
    scores = groups(folder / "screen/32b", screen, "screen", "32b")
    groups(folder / "null/32b", original(tasks), "null", "32b")
    arms, selection = select_arms(proposals, tasks, probe, scores, local=LOCAL + EXTRA + ("always-detail",))
    old, legacy_selection = select_arms(proposals, tasks, probe, scores, n=4, m=1, local=())
    legacy = []
    for arm in METHODS:
        label = "legacy-" + arm
        legacy.append(label)
        arms[label] = old[arm]
        selection[label] = legacy_selection[arm]
    variants = [dict(task=t, edit=e) for edits in arms.values() for t, e in zip(tasks, edits, strict=True)]
    task_by_id = {t["id"]: t for t in tasks}
    matches = read(folder / "matched.json")
    assert len(matches["matches"]) == 20
    assert matches["catalog_sha256"] == digest(read(folder / "catalog.json"))
    ids = set()
    for pair in matches["matches"]:
        t = task_by_id[pair["id"]]
        assert t["id"] not in ids and pair["eligible"]
        ids.add(t["id"])
        assert digest(probe[key(dict(task=t, edit=None))]) == pair["source"]
        for side in ("left", "right"):
            opt = pair[side]
            assert opt["valid"] and opt["witness"] in pair["eligible"]
            variants.append(dict(task=t, edit=opt["edit"]))
    save_spec(
        folder / "frozen.json",
        variants,
        tasks=tasks,
        arms=arms,
        selection=selection,
        policies=list(POLICIES),
        n=N,
        m=M,
        legacy=legacy,
        legacy_n=4,
        legacy_m=1,
        matched=matches,
    )
    print(
        "Frozen",
        len({key(v) for v in variants}),
        "versions,",
        len(ids),
        "matched seeds",
        {k: sum(e is not None for e in es) for k, es in arms.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    freeze(p.parse_args().folder)
