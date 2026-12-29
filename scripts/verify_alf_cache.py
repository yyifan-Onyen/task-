"""Cross-check rendered commands against the unoptimized TextWorld grammar."""

import os
import random
from multiprocessing import Pool

from tgte.alf_cache import cache_command_rendering, install
from tgte.io import save
from tgte.native import AlfWorld
from tgte.splits import ROOT, tasks


def init():
    global agent, grammar, cached, native
    from textworld.envs.pddl.textgen import ContextSensitiveGrammar

    install()
    grammar = ContextSensitiveGrammar
    native = grammar.derive
    cache_command_rendering()
    cached = grammar.derive
    agent = AlfWorld(0, None)


def check(t):
    native_states = []
    cached_states = []
    actions = []
    rng = random.Random(t["seed"])
    n = 0 if t["split"] == "test" else 6
    for use_cache in [True, False]:
        grammar.derive = cached if use_cache else native
        first = agent.reset(t)
        states = cached_states if use_cache else native_states
        states.append((first, agent.game.state.admissible_commands))
        for i in range(n):
            if use_cache:
                cmd = rng.choice(agent.game.state.admissible_commands)
                actions.append(cmd)
            frame = agent.step(actions[i])
            states.append((frame, agent.game.state.admissible_commands))
            if frame["done"]:
                break
    if native_states != cached_states:
        print("MISMATCH", t["id"], flush=True)
        return t["id"]
    return None


if __name__ == "__main__":
    items = [t for part in ("train", "dev", "test") for t in tasks("alfworld", part)]
    errors = []
    with Pool(int(os.environ.get("CHECK_WORKERS", 12)), initializer=init) as p:
        for i, bad in enumerate(p.imap_unordered(check, items)):
            if bad:
                errors.append(bad)
            if (i + 1) % 25 == 0:
                print(i + 1, flush=True)
    save(ROOT / "runs/logs/alf_equivalence.json", dict(checked=len(items), errors=errors))
    print("checked", len(items), "errors", errors, flush=True)
    assert not errors
