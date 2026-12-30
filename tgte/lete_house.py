"""Generate ALFWorld placement goals without changing the domain or initial state (Python 3.8)."""

import itertools
import re
from pathlib import Path

from tgte.core import digest, read, write
from tgte.house import ALF_ROOT, Household

ROOT = Path("runs/lete/alf")
OPS = {"clean": ("isClean", "clean"), "heat": ("isHot", "hot"), "cool": ("isCool", "cool")}


def unpack_edit(path, ops):
    """TTE additionally permits one explicit replacement of the destination."""
    _, obj, _, dest, _ = path.split("/")[1].split("-")
    if ops and ops[0].startswith("to:"):
        dest, ops = ops[0][3:], ops[1:]
        if not re.fullmatch("[A-Za-z]+", dest):
            raise ValueError(dest)
    return obj, dest, ops


def instantiate(path, ops):
    raw = read(ALF_ROOT / path)
    obj, dest, ops = unpack_edit(path, ops)
    description = (
        "put a " + " ".join([OPS[o][1] for o in ops] + [obj.lower()]) + " in " + dest.lower() + "."
    )
    facts = " ".join("({} ?o)".format(OPS[o][0]) for o in ops)
    goal = """(:goal (exists (?r - receptacle) (exists (?o - object)
        (and (objectType ?o %sType) (receptacleType ?r %sType)
             (inReceptacle ?o ?r) %s)))))""" % (obj, dest, facts)
    header = raw["pddl_problem"].split("(:goal")[0]
    raw["pddl_problem"] = header + goal
    raw["grammar"], n = re.subn(
        r'("task":\s*\[\s*\{\s*"rhs":\s*")[^"]*"',
        lambda m: m[1] + "Your task is to: " + description + '"',
        raw["grammar"],
    )
    assert n == 1
    return raw, description


def candidates():
    result = []
    for group in ("valid_unseen", "train"):
        files = sorted(
            (ALF_ROOT / group).glob("pick_*/*/game.tw-pddl"),
            key=lambda p: digest([20261230, str(p.relative_to(ALF_ROOT))]),
        )
        seen = set()
        for p in files:
            fam, obj, _, dest, floor = p.parent.parent.name.split("-")
            if "simple" not in fam and "then_place" not in fam:
                continue
            if group == "train" and (obj, dest, floor) in seen:
                continue
            init = read(p)["pddl_problem"].lower().split("(:goal")[0]
            ops = [
                v
                for v, r in [("clean", "sinkbasin"), ("heat", "microwave"), ("cool", "fridge")]
                if "(" + v + "able " + obj.lower() + "_bar" in init and r + "type)" in init
            ]
            if len(ops) < 2 or "clean" not in ops:
                continue
            seen.add((obj, dest, floor))
            path = str(p.relative_to(ALF_ROOT))
            result.append(dict(id=path, ops=ops, split=group, seed=int(digest(path)[:8], 16)))
    return result


class EditedHouse(Household):
    def reset(self, task, edit, seed):
        import random

        import textworld
        from textworld.envs.pddl.pddl import PddlEnv

        _, demangler = self.shared
        random.seed(task["seed"])
        key = (task["id"], tuple(edit or []))
        if self.game is None:
            self.game = demangler(shuffle=False)(PddlEnv(textworld.EnvInfos(won=True, moves=True)))
        if self.key != key:
            data, _ = instantiate(*key)
            self.game.load(data)
            self.key = key
        return self.state(self.game.reset())


def route(game, task, ops):
    """Simulate legal actions. The privileged initial facts are confined to verification."""
    obj, dest, ops = unpack_edit(task["id"], ops)
    obj, dest = obj.lower(), dest.lower()

    def name(var):
        return game.game._entity_infos[var.name].name

    locations = sorted(
        (name(f.arguments[0]), name(f.arguments[1]))
        for f in game.game.state["_facts"]
        if f.name == "inreceptacle" and name(f.arguments[0]).startswith(obj + " ")
    )
    if not locations:
        return []
    item, source = locations[0]
    places = sorted(c[6:] for c in game.game.state["admissible_commands"] if c.startswith("go to "))
    commands = []

    def act(c):
        if c in game.game.state["admissible_commands"]:
            game.step(c)
            commands.append(c)

    def visit(place):
        act("go to " + place)
        act("open " + place)

    visit(source)
    act("take " + item + " from " + source)
    for op in ops:
        k = {"clean": "sinkbasin", "heat": "microwave", "cool": "fridge"}[op]
        target = next((v for v in places if v.startswith(k + " ")), None)
        if target is None:
            return []
        visit(target)
        act(op + " " + item + " with " + target)
    target = next((v for v in places if v.startswith(dest + " ")), None)
    if target is None:
        return []
    visit(target)
    act("put " + item + " in/on " + target)
    return commands


def verify(task, shared):
    game = EditedHouse(0, shared)

    def play(ops, commands=None):
        state = game.reset(task, ops, 233)
        if state["won"]:
            return [], [state], False
        if commands is None:
            commands = route(game, task, ops)
            state = game.reset(task, ops, 233)
        frames = [state]
        for c in commands:
            frames.append(game.step(c))
            if frames[-1]["done"]:
                break
        return commands, frames, frames[-1]["won"] and len(commands) <= 30

    initial, states, success = play([])
    if not success:
        return None
    original = instantiate(task["id"], [])[1]
    options = []
    for n in (1, 2):
        for ops in itertools.combinations(task["ops"], n):
            if "heat" in ops and "cool" in ops:
                continue
            commands, frames, ok = play(ops)
            if not ok or not commands:
                continue
            _, _, stale = play(ops, initial)
            if stale:
                continue
            # Removing exactly one operation must make this concrete plan fail.
            misses = []
            for e in ops:
                stripped = [c for c in commands if not c.startswith(e + " ")]
                if len(stripped) == len(commands):
                    break
                _, _, accepted = play(ops, stripped)
                if accepted:
                    break
                misses.append(e)
            if len(misses) != n:
                continue
            options.append(
                dict(
                    edit=list(ops),
                    ids=[task["ops"].index(o) for o in ops],
                    actions=commands,
                    replay_sha256=digest(frames),
                    instruction=instantiate(task["id"], ops)[1],
                )
            )
    if len(options) < 3:
        return None
    return dict(
        task=dict(task, original=original),
        menu=task["ops"],
        choices=options,
        original_actions=initial,
        original_sha256=digest(states),
    )


def build(task):
    path = ROOT / "menus" / (digest(task["id"])[:16] + ".json")
    if not path.exists():
        try:
            raw = read(ALF_ROOT / task["id"])["pddl_problem"].lower()
            declarations = raw.split("(:objects")[1].split(")")[0]
            names = [w for w in declarations.split() if "_bar_" in w]
            if len(names) != len(set(names)):
                out = dict(task=task, choices=[], excluded="pddl-duplicate-object")
            else:
                out = verify(task, setup())
        except KeyError as exc:
            # TextWorld's translator can emit an undeclared val1 for a trivial goal.
            if exc.args != ("val1",):
                raise
            out = dict(task=task, choices=[], excluded="pddl-undeclared-val1")
        write(path, out or dict(task=task, choices=[]))
    return len(read(path)["choices"])


def setup():
    if not hasattr(setup, "shared"):
        setup.shared = Household.setup()
    return setup.shared


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    a = parser.parse_args()
    tasks = candidates()
    chosen = [t for t in tasks if t["split"] == "valid_unseen"] + [
        t for t in tasks if t["split"] == "train"
    ][: a.limit]
    print("available", len(tasks), len(chosen))
    if a.workers == 1:
        print(verify(chosen[0], setup()))
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            for i, n in enumerate(pool.map(build, chosen)):
                print(i, n, flush=True)
        write(ROOT / "candidates.json", chosen)
