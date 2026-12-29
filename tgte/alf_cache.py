"""Cache deterministic PDDL translations. The simulator still resets and steps."""

import hashlib
import json
import os
import pickle
import sys
from functools import lru_cache

import fast_downward

from tgte.splits import ALF_ROOT, ROOT, tasks

CACHE = ROOT / "data/alf_sas"
_original = fast_downward.pddl2sas


@lru_cache(maxsize=24)
def cached(domain, problem, verbose=False, optimize=False):
    key = hashlib.sha256((domain + "\0" + problem + str(optimize)).encode()).hexdigest()
    filename = CACHE / (key + ".pkl")
    if filename.exists():
        with filename.open("rb") as f:
            return pickle.load(f)
    # Fast Downward temporarily replaces argv.
    saved = sys.argv
    try:
        task = _original(domain, problem, verbose=verbose, optimize=optimize)
    finally:
        sys.argv = saved
    temp = filename.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("wb") as f:
        pickle.dump(task, f, protocol=5)
    os.replace(temp, filename)
    return task


def install():
    CACHE.mkdir(parents=True, exist_ok=True)
    fast_downward.pddl2sas = cached
    from textworld.envs.pddl import logic

    logic.GameLogic = lru_cache(maxsize=256)(logic.GameLogic)


def _prepare(item):
    d = json.loads((ALF_ROOT / item["id"]).read_text())
    try:
        for mode in [False, True]:
            cached(d["pddl_domain"], d["pddl_problem"], optimize=mode)
    except (Exception, SystemExit) as exc:
        return (item["id"], repr(exc))
    return None


if __name__ == "__main__":
    from multiprocessing import Pool

    CACHE.mkdir(parents=True, exist_ok=True)
    missing = []
    batch = [t for part in ["dev", "train", "test"] for t in tasks("alfworld", part)]
    with Pool(int(os.environ.get("PREP_CPUS", 14))) as pool:
        for i, err in enumerate(pool.imap_unordered(_prepare, batch)):
            if err:
                missing.append(err)
                print(err, flush=True)
            if (i + 1) % 25 == 0:
                print(i + 1, len(batch), flush=True)
    print("errors", missing, flush=True)
    if missing:
        raise RuntimeError("One or more selected games failed to compile")


def cache_command_rendering():
    """Memoize the fixed ALF command strings, never feedback or applicability.

    ALF's go-to command names a stationary receptacle at a location in the
    game. More than one receptacle can occupy a single location, so
    the cache key must also include the grounded receptacle ID. TextWorld
    still computes the list of applicable PDDL operators after every step.
    """
    from textworld.envs.pddl.textgen import ContextSensitiveGrammar
    from textworld.logic import Rule

    Rule.parse_conjunctive_query = staticmethod(lru_cache(1024)(Rule.parse_conjunctive_query))
    derive = ContextSensitiveGrammar.derive
    names = {}

    def memo(self, start, context=None):
        if start.startswith("go to [") and "r" in context["variables"]:
            key = (
                context["state"].pddl_problem,
                context["variables"]["lend"].id,
                context["variables"]["r"].id,
                start,
            )
            if key not in names:
                names[key] = derive(self, start, context)
            return names[key]
        return derive(self, start, context or {})

    ContextSensitiveGrammar.derive = memo
