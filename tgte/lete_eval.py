"""Interleaved trials for every arm, then one independent frozen evaluation per distinct item."""

import argparse
import random
from collections import Counter

from tgte import lete_alf, lete_solve, lete_table
from tgte.core import digest, read, write
from tgte.lete_editor import apply_adapter, best, choose, data, prepare
from tgte.lete_grpo import config, load_base, runs
from tgte.lete_pool import SEED, SIZES, R, W, frozen
from tgte.solve import jobs_for, model_info


def arms(env, s):
    return ["prompt", "random", "rule"] + [c["run"] for c in runs() if c["env"] == env and c["size"] == s]


def rule(m, j, y):
    tried = set(m["choices"][j]["ids"])
    others = [k for k in range(len(m["choices"])) if k != j]
    preferred = []
    for k in others:
        ids = set(m["choices"][k]["ids"])
        if y < 4 and len(tried - ids) == len(ids - tried) == 1:
            preferred.append(k)
        if y > 4 and tried < ids and len(ids - tried) == 1:
            preferred.append(k)
    return min(preferred or others, key=lambda k: digest([SEED, "rule", m["task"]["id"], k]))


def root(env, s):
    return R / "evaluation" / env / s


def history(env, s, t):
    if t:
        return read(root(env, s) / f"history-{t}.json")
    return {a: {i: [] for i in data(env)[1]["test"]} for a in arms(env, s)}


def active(env, s, t):
    return ["three"] if t == 3 else arms(env, s)


def propose(env, s, t, shard, shards):
    hist = history(env, s, t - 1)
    menus, split = data(env)
    ids = split["test"]
    base = tok = None
    for run in active(env, s, t)[shard::shards]:
        if run in ("rule", "random"):
            continue
        path = root(env, s) / f"proposals-{t}" / (run + ".json")
        if path.exists():
            continue
        if base is None:
            base, tok = load_base(s)
        c = config(env, s, run) if run != "prompt" else dict(feedback=True, tau=0.5)
        model = base if run == "prompt" else apply_adapter(base, c)
        prompts = prepare(env, ids, tok, c["tau"])
        js, cost = choose(model, tok, prompts, hist[run], c["feedback"])
        write(path, dict(actions=js, cost=cost))
        if run != "prompt":
            base = model.unload()
        print(path, cost, flush=True)


def proposals(env, s, t):
    hist = history(env, s, t - 1)
    menus, split = data(env)
    result = {}
    for run in active(env, s, t):
        if run == "rule":
            js = (
                result["prompt"] if t == 1 else {i: rule(menus[i], *hist[run][i][0]) for i in split["test"]}
            )
        elif run == "random":
            js = {
                i: random.Random(digest([SEED, "random", i])).sample(range(len(menus[i]["choices"])), 2)[
                    t - 1
                ]
                for i in split["test"]
            }
        else:
            js = read(root(env, s) / f"proposals-{t}" / (run + ".json"))["actions"]
        assert set(js) == set(split["test"])
        for i, j in js.items():
            assert 0 <= j < len(menus[i]["choices"])
            assert j not in {k for k, y in hist[run][i]}
            assert len(hist[run][i]) == t - 1
        result[run] = js
    return result


def last(env):
    return 3 if env == "web" else 2


def freeze_choices(env):
    selections = {}
    for s in SIZES:
        hist = history(env, s, last(env))
        chosen = {}
        for run, by_id in hist.items():
            tau = {"tau25": 0.25, "tau75": 0.75}.get(run, 0.5)
            assert all(len(h) == (3 if run == "three" else 2) for h in by_id.values())
            chosen[run] = {i: best(h, tau) for i, h in by_id.items()}
        chosen["original"] = {i: None for i in hist["lete0"]}
        if env == "web":
            chosen["once"] = {i: h[0][0] for i, h in hist["lete0"].items()}
        selections[s] = chosen
    for s, other in (SIZES, SIZES[::-1]):
        foreign = selections[other]
        selections[s].update({"cross-" + k: v for k, v in foreign.items() if k.startswith("lete")})
    frozen(R / "evaluation" / env / "locked.json", selections)


def trial_keys(env, s, t):
    if t == 0:
        choices = read(R / "evaluation" / env / "locked.json")[s]
        submitted = set()
    else:
        choices = proposals(env, s, t)
        submitted = {(i, j) for a in history(env, s, t - 1).values() for i, h in a.items() for j, y in h}
    keys = {(i, j) for a in choices.values() for i, j in a.items()} - submitted
    return sorted(keys, key=lambda pair: digest([SEED, pair]))


def variant(env, m, j):
    if env == "alf":
        return lete_alf.variant(m, j)
    if j is None:
        return dict(task=m["task"], edit=None, lete=True)
    return dict(task=m["task"], edit=m["choices"][j]["edit"])


def stage(env, t):
    return env + ("-trial" if t else "-final")


def blocks(env, s, t):
    menus, _ = data(env)
    keys = trial_keys(env, s, t)
    n = lete_alf.WORKERS if env == "alf" else 24
    for k in range(0, len(keys), n):
        pairs = keys[k : k + n]
        yield f"{t}-{k:04}", pairs, [variant(env, menus[i], j) for i, j in pairs]


def score(env, s, t):
    engine = lete_alf if env == "alf" else lete_solve
    engine.execute(s, stage(env, t), ((n, v) for n, keys, v in blocks(env, s, t)))


def collect(env, s, t):
    engine = lete_alf if env == "alf" else lete_table
    info = model_info(s + "-lora", env="alfworld" if env == "alf" else "webshop")
    cost = Counter()
    measured = []
    phase = stage(env, t)
    for name, pairs, v in blocks(env, s, t):
        path = W / phase / s / (name + ".json")
        wins, c = engine.checked_batch(path, info, v, phase)
        cost.update(c)
        rows = read(path)["rows"]
        for k, ((i, j), w) in enumerate(zip(pairs, wins, strict=True)):
            sample = rows[8 * k : 8 * k + 8]
            tokens = {
                f: sum(step[f] for r in sample for step in r["steps"])
                for f in ["input_tokens", "output_tokens"]
            }
            measured.append(dict(i=i, j=j, w=w, seconds=c["seconds"] / len(v), **tokens))
    frozen(root(env, s) / f"scores-{t}.json", dict(scores=measured, cost=cost))
    print(env, s, phase, t, len(measured), cost, flush=True)
    if t:
        ys = {
            (r["i"], r["j"]): r["w"]
            for k in range(1, t + 1)
            for r in read(root(env, s) / f"scores-{k}.json")["scores"]
        }
        hist = history(env, s, t - 1)
        for run, js in proposals(env, s, t).items():
            for i, j in js.items():
                hist[run][i].append([j, ys[i, j]])
        frozen(root(env, s) / f"history-{t}.json", hist)
    else:
        ys = {(r["i"], r["j"]): r["w"] for r in measured}
        chosen = read(R / "evaluation" / env / "locked.json")[s]
        for i, j in ys:
            v = variant(env, data(env)[0][i], j)
            before, after = [
                {r["seed"] for r in jobs_for([v], "lete-" + stage(env, trial), info["policy"])}
                for trial in (1, 0)
            ]
            assert len(before | after) == 16
        frozen(
            root(env, s) / "results.json",
            {arm: {i: ys[i, j] for i, j in a.items()} for arm, a in chosen.items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=("web", "alf"))
    p.add_argument("mode", choices=("propose", "score", "collect", "lock"))
    p.add_argument("round", type=int, nargs="?", default=0)
    p.add_argument("size", nargs="?")
    p.add_argument("shard", nargs="?", type=int, default=0)
    p.add_argument("shards", nargs="?", type=int, default=1)
    a = p.parse_args()
    if a.mode == "lock":
        freeze_choices(a.env)
    elif a.mode == "collect":
        for s in SIZES:
            collect(a.env, s, a.round)
    elif a.mode == "score":
        score(a.env, a.size, a.round)
    else:
        propose(a.env, a.size, a.round, a.shard, a.shards)
