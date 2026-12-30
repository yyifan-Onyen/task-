"""Generate and validate 10 PDDL goals on the same initial state (ALFWorld v2.1.1)."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tgte.core import digest, read, write
from tgte.house import ALF_ROOT
from tgte.lete_house import EditedHouse, candidates, instantiate, route, setup, unpack_edit

OUTPUT = Path("runs/tte/alf-verified")
INITIAL = Path("runs/tte/alf-menu")
DESTINATIONS = ["Cabinet", "Shelf", "DiningTable", "SideTable", "CounterTop"]
OPS = [["clean"], ["heat"], ["cool"], ["clean", "heat"], ["clean", "cool"]]


def play(game, task, edit, commands):
    frames = [game.reset(task, edit, 233)]
    for action in commands:
        if frames[-1]["done"]:
            break
        frames.append(game.step(action))
    return frames


def verify(task):
    path = task["id"]
    raw = read(ALF_ROOT / path)["pddl_problem"].lower()
    names = [w for w in raw.split("(:objects")[1].split(")")[0].split() if "_bar_" in w]
    if len(set(names)) != len(names):
        return None
    game = EditedHouse(0, setup())

    def witness(edit, old=None, other=None):
        state = game.reset(task, edit, 233)
        if state["won"]:
            return None
        actions = route(game, task, edit)
        if not actions or len(actions) > 30:
            return None
        frames = play(game, task, edit, actions)
        if not frames[-1]["won"] or len(frames) != len(actions) + 1:
            return None
        instruction = instantiate(path, edit)[1]
        assert instruction in frames[0]["obs"].lower()
        # The base plan, an otherwise correct plan with the wrong destination,
        # and a plan missing any requested operation must all be rejected.
        negatives = [v for v in (old, other) if v]
        for op in unpack_edit(path, edit)[2]:
            stripped = [a for a in actions if not a.startswith(op + " ")]
            if len(stripped) + 1 != len(actions):
                return None
            negatives.append(stripped)
        if any(play(game, task, edit, seq)[-1]["won"] for seq in negatives):
            return None
        return dict(
            edit=edit,
            instruction=instruction,
            actions=actions,
            replay_sha256=digest(frames),
            negatives=len(negatives),
        )

    original = witness([])
    if not original:
        return None
    first = [witness(ops, original["actions"]) for ops in OPS]
    if not all(first):
        return None
    dest = unpack_edit(path, [])[1]
    places = [s for s in DESTINATIONS if s != dest and s.lower() + "type)" in raw.split("(:goal")[0]]
    ordered = sorted(places, key=lambda a: digest([path, a]))
    for place in ordered + [s for s in ["SinkBasin", "Fridge", "Microwave"] if s != dest]:
        second = []
        for j in [-1, 0, 1, 2, 3 + int(digest(path)[0], 16) % 2]:
            alt = ["to:" + place] + (OPS[j] if j >= 0 else [])
            try:
                choice = witness(alt, original["actions"], first[j]["actions"] if j >= 0 else None)
            except KeyError as exc:
                # The translator sometimes drops val1 on trivial or unreachable goals.
                if exc.args != ("val1",):
                    raise
                game = EditedHouse(0, setup())
                break
            if not choice:
                break
            second.append(choice)
        if len(second) == 5:
            return dict(
                task=dict(task, original=original["instruction"]),
                choices=first + second,
                original_actions=original["actions"],
                original_sha256=original["replay_sha256"],
            )
    return None


def build(task):
    path = OUTPUT / (digest(task["id"])[:16] + ".json")
    if not path.exists():
        try:
            previous = INITIAL / path.name
            result = (read(previous) if previous.exists() else None) or verify(task)
        except KeyError as exc:
            if exc.args != ("val1",):
                raise
            result = None
        write(path, result)
    return bool(read(path))


def pool():
    tasks = candidates()
    seen = set()
    for task in tasks:
        key = tuple(task["id"].split("/")[1].split("-")[1:])
        if len(task["ops"]) == 3 and key not in seen:
            yield task
            seen.add(key)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=346)
    args = p.parse_args()
    tasks = list(pool())[args.start : args.limit]
    print("available", len(tasks))
    with ProcessPoolExecutor(args.workers) as executor:
        counts = Counter()
        for n, ok in enumerate(executor.map(build, tasks)):
            counts[ok] += 1
            print(n, counts, flush=True)
    write(OUTPUT / f"tasks-{args.start}-{args.limit}.json", tasks)
