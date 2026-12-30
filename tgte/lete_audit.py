"""Cross-check all training runs, the locked choices and public scores; optionally check local weights."""

import argparse
from collections import Counter

import numpy as np

from tgte.core import digest, passes, read, write
from tgte.lete_editor import best, data
from tgte.lete_eval import history, last, root
from tgte.lete_grpo import adapter_id, paths, runs
from tgte.lete_pool import SIZES, R
from tgte.lgte_pool import purchase


def verify_adapter(folder, sha):
    from safetensors import safe_open

    a = folder / "adapter"
    assert sha == adapter_id(a)
    params = read(a / "adapter_config.json")
    assert params["r"] == 16 and set(params["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj"}
    with safe_open(a / "adapter_model.safetensors", framework="pt", device="cpu") as src:
        assert all("lora_" in k for k in src.keys())
        assert all(np.isfinite(src.get_tensor(k).float().numpy()).all() for k in src.keys())
        assert any("lora_B" in k and src.get_tensor(k).count_nonzero().item() > 0 for k in src.keys())


def verify_solver(c, folder, curve, train_ids, local):
    from tgte.lete_value import schedule

    pairs = schedule(c["seed"], train_ids)
    menus, _ = data("web")
    js = read(R / f"train-{c['size']}-lete0.json")["chosen"]
    assert set(js) == set(train_ids)
    for k, (step, pair) in enumerate(zip(curve, pairs, strict=True)):
        assert step["parents"] == list(pair)
        if not local:
            continue
        episode = read(folder / "episodes" / f"{k:02}.json")
        assert episode["seed"] == int(digest([c["seed"], k])[:8], 16)
        rows = episode["rows"]
        assert len(rows) == 16
        for j, r in enumerate(rows):
            i = pair[j // 8]
            m = menus[i]
            edit = m["choices"][js[i]]["edit"] if c["mix"] and j >= 8 else None
            assert r["task"] == m["task"] and r["edit"] == edit
            assert r["ok"] == passes(m["task"], purchase(r["frames"][-1]), edit)
            assert all(len(s["ids"]) == s["output_tokens"] for s in r["steps"])
        assert sum(r["ok"] for r in rows) / 16 == step["reward"]
        assert sum(s["output_tokens"] for r in rows for s in r["steps"]) == step["output_tokens"]
    test = read(R / "value" / c["size"] / (c["run"] + ".json"))
    assert test["cost"]["episodes"] == 960
    for ys in test["scores"].values():
        assert set(ys) == set(data("web")[1]["test"]) and all(0 <= w <= 8 for w in ys.values())


def verify_scores(env, s):
    menus, split = data(env)
    ids = split["test"]
    table = read(R / (env + "-table.json"))[s]
    assert set(table["wins"]) == set(split["train"] + split.get("dev", []))
    for i, ys in table["wins"].items():
        assert len(ys) == len(menus[i]["choices"]) and all(0 <= w <= 8 for w in ys)
    assert 8 * sum(map(len, table["wins"].values())) == table["cost"]["episodes"]
    path = root(env, s)
    scores = {}
    for t in range(last(env) + 1):
        block = read(path / f"scores-{t}.json")
        assert block["cost"]["episodes"] == 8 * len(block["scores"])
        for r in block["scores"]:
            key = (bool(t), r["i"], r["j"])
            assert key not in scores and 0 <= r["w"] <= 8 and r["i"] in ids
            scores[key] = r["w"]
    hist = history(env, s, last(env))
    chosen = read(R / "evaluation" / env / "locked.json")
    final = read(path / "results.json")
    assert set(final) == set(chosen[s])
    seen = set()
    for arm, a in chosen[s].items():
        assert set(a) == set(ids) == set(final[arm])
        for i, j in a.items():
            assert final[arm][i] == scores[False, i, j]
            seen.add((False, i, j))
            if arm == "original":
                assert j is None
            elif arm == "once":
                assert j == hist["lete0"][i][0][0]
            elif arm.startswith("cross-"):
                assert j == chosen[next(b for b in SIZES if b != s)][arm[6:]][i]
            else:
                h = hist[arm][i]
                assert len(h) == len(set(k for k, y in h)) == (3 if arm == "three" else 2)
                for k, y in h:
                    assert 0 <= k < len(menus[i]["choices"]) and y == scores[True, i, k]
                    seen.add((True, i, k))
                assert j == best(h, {"tau25": 0.25, "tau75": 0.75}.get(arm, 0.5))
    assert seen == set(scores)
    return dict(
        parents=len(ids),
        arms=len(final),
        table_episodes=table["cost"]["episodes"],
        trial_episodes=sum(k[0] for k in seen) * 8,
        final_episodes=sum(not k[0] for k in seen) * 8,
    )


def audit(local):
    counts, updates = Counter(), Counter()
    adapters = set()
    assert read(R / "manifest.json") == list(runs())
    for c in runs():
        folder, path = paths(c)
        r = read(path)
        assert r["config"] == c and r["verl"] == "0.8.0" and r["rank"] == 16
        assert r["curve_sha256"] == digest(r["curve"])
        assert len(r["curve"]) == (52 if c["env"] == "solver" else 64)
        assert any(x["grad"] > 0 for x in r["curve"])
        assert all(np.isfinite(x["grad"]) and 0 <= x["reward"] <= 1.000001 for x in r["curve"])
        counts[c["env"]] += 1
        updates[c["env"]] += len(r["curve"])
        adapters.add(r["adapter_sha256"])
        if local:
            verify_adapter(folder, r["adapter_sha256"])
        if c["env"] == "solver":
            verify_solver(c, folder, r["curve"], data("web")[1]["train"], local)
        else:
            assert c["run"] in read(root(c["env"], c["size"]) / "results.json")
    assert sum(counts.values()) == 38
    results = {env: {s: verify_scores(env, s) for s in SIZES} for env in ["web", "alf"]}
    report = dict(counts=counts, steps=updates, distinct_adapters=len(adapters), environments=results)
    if local:
        write(R / "audit.json", report)
    elif (R / "audit.json").exists():
        assert report == read(R / "audit.json")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local", action="store_true")
    audit(p.parse_args().local)
