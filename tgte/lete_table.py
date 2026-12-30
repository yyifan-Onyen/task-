"""Audit WebShop trials, measure coverage and estimate the incremental value of feedback."""

import argparse
import gzip
import json
from collections import Counter

import numpy as np

from tgte.core import TEMPERATURE, K, digest, instruction, passes, read, write
from tgte.lete_pool import SEED, SIZES, R, W, frozen, menu
from tgte.lete_solve import table_blocks
from tgte.lgte_pool import purchase
from tgte.solve import BROWSING, SYSTEM, jobs_for, model_info


def checked_batch(path, info, variants, stage):
    batch = read(path)
    tag = "lete-" + stage
    jobs = list(jobs_for(variants, tag, info["policy"]))
    assert batch["key"] == digest([info, K, TEMPERATURE, SYSTEM, BROWSING, jobs])
    assert batch["model"] == info and batch["phase"] == tag
    cost = Counter(episodes=len(jobs), seconds=batch["seconds"])
    wins = []
    for job, row in zip(jobs, batch["rows"], strict=True):
        assert all(row[k] == v for k, v in job.items())
        assert len(row["steps"]) + 1 == len(row["frames"]) <= K + 1
        last = row["frames"][-1]
        assert last["done"] or len(row["steps"]) == K
        assert instruction(row["task"], row["edit"]) in row["frames"][0]["obs"]
        assert row["ok"] == passes(row["task"], purchase(last), row["edit"])
        for j, s in enumerate(row["steps"]):
            assert s["seed"] == int(digest([row["seed"], j])[:8], 16)
            for k in ("input_tokens", "output_tokens"):
                cost[k] += s[k]
        wins.append(int(row["ok"]))
    return np.array(wins).reshape(-1, 8).sum(1).tolist(), cost


def summarize(ys, ids):
    counts = np.array([sum(2 <= n <= 6 for n in ys[i]) for i in ids])
    a = np.concatenate([ys[i] for i in ids])
    return dict(
        parents=len(ids),
        variants=len(a),
        hist=np.bincount(a, minlength=9).tolist(),
        moderate=int(counts.sum()),
        median=float(np.median(counts)),
        empty=int((counts == 0).sum()),
        per_parent=dict(zip(ids, counts.tolist())),
    )


def collect(initial):
    split = read(R / "split.json")
    out = {}
    for s in SIZES:
        info = model_info(s + "-lora")
        ys = {i: [] for i in split["train"] + split["dev"]}
        cost = Counter()
        for stage in ["table"] if initial else ["table", "extra"]:
            for name, variants in table_blocks(stage):
                path = W / stage / s / (name + ".json")
                wins, c = checked_batch(path, info, variants, stage)
                ys[variants[0]["task"]["id"]].extend(wins)
                cost.update(c)
        for i, row in ys.items():
            m = read(W / "menu" / (i + ".json")) if initial else menu(i)
            assert len(row) == len(m["choices"]) and len(row) > 0
        out[s] = dict(
            wins=ys, cost=cost, train=summarize(ys, split["train"]), dev=summarize(ys, split["dev"])
        )
        print(s, out[s]["train"]["empty"], out[s]["dev"]["empty"], cost, flush=True)
    if initial:
        write(R / "initial-table.json", out)
        augment = any(a["train"]["empty"] >= len(split["train"]) * 0.2 for a in out.values())
        frozen(R / "augment.json", dict(ids=sum(split.values(), []) if augment else []))
    else:
        write(R / "web-table.json", out)
        save_menus()
        write(R / "feedback-cv.json", {s: feedback(out[s]["wins"]) for s in SIZES})


def save_menus():
    split = read(R / "split.json")
    doc = {i: menu(i) for i in sum(split.values(), [])}
    with gzip.GzipFile(R / "verified.json.gz", "wb", mtime=0) as f:
        f.write(json.dumps(doc, separators=(",", ":")).encode())


def pair_features(m, y):
    """Rows are ordered pairs on one parent, never split between folds."""
    phi = np.array([x["simple"] for x in m["choices"]], float)
    binary = np.zeros((len(y), len(m["menu"])))
    for k, item in enumerate(m["choices"]):
        binary[k, item["ids"]] = 1
    i, j = np.where(~np.eye(len(y), dtype=bool))
    share = (binary @ binary.T)[i, j, None]
    common = ((phi[:, :5] > 0) * 1.0) @ ((phi[:, :5] > 0) * 1.0).T
    before = np.column_stack([phi[i], phi[j], share, common[i, j]])
    score = np.array(y)[i, None] / 8.0
    extra = np.column_stack([score, score * share, score * common[i, j, None], score * phi[j, :5]])
    return np.column_stack([before, extra]), np.array(y)[j] / 8.0, before.shape[1]


def feedback(ys):
    rows = [pair_features(menu(i), r) for i, r in ys.items()]
    folds = np.array_split(np.random.default_rng(SEED).permutation(len(rows)), 5)
    y = np.concatenate([r[1] for r in rows])
    x = np.concatenate([r[0] for r in rows])
    idx = np.repeat(np.arange(len(rows)), [len(r[1]) for r in rows])
    weights = np.concatenate([np.full(len(r[1]), len(y) / len(rows) / len(r[1])) for r in rows])
    p = np.zeros((len(y), 2))
    for part in folds:
        test = np.isin(idx, part)
        train = ~test
        w = weights[train]
        z = x[train]
        mu = np.average(z, axis=0, weights=w)
        sigma = np.maximum(1e-8, np.sqrt(np.average((z - mu) ** 2, axis=0, weights=w)))
        z = (z - mu) / sigma
        center = np.average(y[train], weights=w)
        for k, d in enumerate([rows[0][2], x.shape[1]]):
            a = z[:, :d]
            coef = np.linalg.solve((a.T * w) @ a + np.eye(d), a.T @ (w * (y[train] - center)))
            p[test, k] = center + ((x[test, :d] - mu[:d]) / sigma[:d]) @ coef
    # Fixed out-of-fold predictions, bootstrap whole parents with equal total weight per parent.
    items = np.column_stack([y, y * y, (y - p[:, 0]) ** 2, (y - p[:, 1]) ** 2])
    stats = np.add.reduceat(items, np.r_[0, np.cumsum([len(r[1]) for r in rows])[:-1]], axis=0)
    stats /= np.array([len(r[1]) for r in rows])[:, None]
    sample = np.random.default_rng(SEED).integers(len(rows), size=(10000, len(rows)))
    a, b, c, d = np.vstack([stats.mean(0), stats[sample].mean(1)]).T
    r2 = 1 - c / (b - a * a)
    r2plus = 1 - d / (b - a * a)
    return dict(
        tasks=len(rows),
        pairs=len(x),
        without=float(r2[0]),
        with_feedback=float(r2plus[0]),
        gain=float(r2plus[0] - r2[0]),
        ci95=np.quantile((r2plus - r2)[1:], [0.025, 0.975]).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--initial", action="store_true")
    collect(p.parse_args().initial)
