"""Two pre-registered feasibility checks for latent-guided task evolution. No rollouts, no training.

State: the page where frozen Qwen3-8B bought its usual product on the original task. The instruction on every
page is rewritten with extra requirements, and we read the last prompt token after "click[".
G = log p(Buy), so high G under a violated requirement means the model would repeat the old purchase.

Decisions fixed before any result was computed:
1. Difficulty. Predict the measured 8B success rate of single edits with folds grouped by original task.
   Pass if adding latent directions to the simple features raises held-out R2 with a 95% CI above 0
   (tasks resampled). Permuted directions within edit type are the null.
2. Additivity. Pass if summed directions explain at least half of the squared shift caused by the joint
   requirements (median combination), and patched scores rank combinations within a task better than
   adding up single-requirement scores, 95% CI above 0.
"""

import argparse
import copy
import itertools
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tgte.core import digest, instruction, load_spec, meets, order, product, read, sentence, write
from tgte.solve import model_info, prompt
from tgte.study import control

LAYERS = (9, 18, 24, 30)
RUN, RESULT = Path("runs/latent"), Path("results/latent")
FIELDS = ("max_cents", "title", "features", "description", "option")


def feasible(combo):
    """One known product meets everything, with at most one price and one option requirement."""
    fields = Counter(o["edit"]["field"] for o in combo)
    shared = set.intersection(*[set(o["eligible_in_search"]) for o in combo])
    return bool(shared) and fields["max_cents"] <= 1 and fields["option"] <= 1


def cases():
    pool = load_spec("results/expanded/frozen.json")
    wins, old = defaultdict(int), defaultdict(list)
    for file in sorted(Path("runs/tgte/expanded/eval/8b").glob("*.json")):
        for r in read(file)["rows"]:
            wins[r["task"]["id"], digest(r["edit"])] += r["ok"]
            if r["edit"] is None and r["ok"]:
                old[r["task"]["id"]].append(r)
    out = []
    for task in {v["task"]["id"]: v["task"] for v in pool["variants"]}.values():
        menu = Path("runs/tgte/expanded/menus", task["id"] + ".json")
        if wins[task["id"], digest(None)] < 4 or not menu.exists():
            continue
        menu = read(menu)
        usual = Counter(r["frames"][-1]["asin"] for r in old[task["id"]]).most_common(1)[0][0]
        row = min((r for r in old[task["id"]] if r["frames"][-1]["asin"] == usual), key=lambda r: r["repeat"])
        bought = order(product(usual), row["frames"][-1]["options"])
        labels = {
            digest(v["edit"]): wins[task["id"], digest(v["edit"])] / 8
            for v in pool["variants"]
            if v["task"]["id"] == task["id"] and v["edit"] and v["edit"] != control(task)
        }
        options = []
        for o in menu["options"]:
            ids, el = menu["search_ids"], o["eligible_in_search"]
            ranks = [ids.index(i) for i in el if i in ids]
            violated = not meets(bought, o["edit"])
            simple = [o["edit"]["field"] == f for f in FIELDS]
            simple += [o["cost"], len(el), min(ranks) if ranks else 60, np.mean(o["available"] or [0]), violated]
            options.append(
                dict(edit=o["edit"], eligible_in_search=el, violated=violated,
                     simple=[float(v) for v in simple], y=labels.get(digest(o["edit"])))
            )  # fmt: skip
        usable = [i for i, o in enumerate(options) if o["violated"] and o["eligible_in_search"]]
        rng = np.random.default_rng(int(digest(["latent", task["id"]])[:8], 16))
        counts, combos = {}, []
        for k, limit in ((2, 20), (3, 10)):
            every = [c for c in itertools.combinations(usable, k) if feasible([options[i] for i in c])]
            counts[k] = len(every)
            pick = rng.permutation(len(every))[:limit]
            combos += [list(every[i]) for i in sorted(pick)]
        out.append(dict(task=task, row=row, options=options, usable=usable, counts=counts, combos=combos))
    return out


def text(case, edits):
    base = instruction(case["task"])
    joint = " ".join([base] + [sentence(e) for e in edits])
    n = len(case["row"]["steps"])
    frames = [dict(f, obs=f["obs"].replace(base, joint)) for f in case["row"]["frames"][:n]]
    return prompt(dict(case["row"], frames=frames, steps=case["row"]["steps"][: n - 1])) + "click["


def extract(shard, shards):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = model_info("8b")["path"]
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    buy = tok("Buy")["input_ids"]
    assert len(buy) == 1
    seen, patch = {}, {}

    def hook(layer):
        def run(_, __, output):
            h = output if torch.is_tensor(output) else output[0]
            if layer in patch:
                h = h.clone()
                h[:, -1] = patch[layer].to(h.dtype)
                return h if torch.is_tensor(output) else (h, *output[1:])
            seen[layer] = h[:, -1].float()

        return run

    for layer in LAYERS:
        model.model.layers[layer - 1].register_forward_hook(hook(layer))

    def score(logits):
        return logits[:, -1].float().log_softmax(-1)[:, buy[0]]

    @torch.inference_mode()
    def read_text(texts, size=16):
        hidden, scores = [], []
        for i in range(0, len(texts), size):
            batch = tok(texts[i : i + size], return_tensors="pt", padding=True).to("cuda")
            position = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            logits = model(**batch, position_ids=position, logits_to_keep=1, use_cache=False).logits
            scores.append(score(logits))
            hidden.append(torch.stack([seen[layer] for layer in LAYERS], 1))
        return torch.cat(hidden), torch.cat(scores)

    @torch.inference_mode()
    def read_latent(cache, last, layer, states):
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(len(states))
        patch[layer] = states
        logits = model(input_ids=last.expand(len(states), 1), past_key_values=c, use_cache=True).logits
        patch.clear()
        return score(logits)

    for case in cases()[shard::shards]:
        singles = [[i] for i in range(len(case["options"]))]
        sets = [[]] + singles + case["combos"]
        texts = [text(case, [case["options"][i]["edit"] for i in s]) for s in sets]
        torch.cuda.synchronize()
        start = time.time()
        hidden, scores = read_text(texts)
        torch.cuda.synchronize()
        text_seconds = time.time() - start
        shift = hidden[1 : 1 + len(singles)] - hidden[0]
        ids = tok(texts[0], return_tensors="pt")["input_ids"].cuda()
        start = time.time()
        with torch.inference_mode():
            cache = model(input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        latent = []
        for j, layer in enumerate(LAYERS):
            states = torch.stack([hidden[0, j] + shift[s, j].sum(0) for s in sets])
            latent.append(read_latent(cache, ids[:, -1:], layer, states))
        torch.cuda.synchronize()
        np.savez_compressed(
            RUN / f"{case['task']['id']}.npz", hidden=hidden.half().cpu().numpy(), scores=scores.cpu().numpy(),
            latent=torch.stack(latent, 1).cpu().numpy(),
            seconds=[text_seconds, (time.time() - start) / len(LAYERS)], sets=len(sets), tokens=ids.shape[1],
        )  # fmt: skip


def interval(values, seed=20261230):
    """Mean over tasks with a percentile interval from 10,000 task resamples."""
    v = np.asarray(values, float)
    picks = np.random.default_rng(seed).integers(len(v), size=(10000, len(v)))
    return dict(mean=float(v.mean()), ci95=np.percentile(v[picks].mean(1), [2.5, 97.5]).tolist(), tasks=len(v))


def folds(groups, k, seed):
    ids = np.random.default_rng(seed).permutation(np.unique(groups))
    return [np.isin(groups, part) for part in np.array_split(ids, k)]


def ridge(K, y, train, test, alpha):
    m = y[train].mean()
    return m + K[np.ix_(test, train)] @ np.linalg.solve(
        K[np.ix_(train, train)] + alpha * np.eye(train.sum()), y[train] - m
    )


ALPHAS = (0.03, 0.1, 0.3, 1, 3, 10)


def predict(kernels, y, groups, repeats=5):
    """Nested grouped CV. Inner folds choose the kernel (layer, weight) and penalty."""
    out = np.zeros(len(y))
    for seed in range(repeats):
        for test in folds(groups, 8, seed):
            train = ~test
            inner = [np.isin(groups, groups[train][f]) for f in folds(groups[train], 5, seed + 99)]
            best = min(
                (sum(((y[v] - ridge(K, y, train & ~v, v, a)) ** 2).sum() for v in inner), i, a)
                for i, K in enumerate(kernels)
                for a in ALPHAS
            )
            out[test] += ridge(kernels[best[1]], y, train, test, best[2]) / repeats
    return out


def kernel(X):
    X = np.asarray(X, float)
    X = X - X.mean(0)
    X = X / np.maximum(X.std(0), 1e-6)
    return X @ X.T / X.shape[1]


def compare(y, groups, a, b, seed=20261230):
    """R2 of a and b, and the paired gain b - a with tasks resampled."""
    names = np.unique(groups)
    rows = [np.flatnonzero(groups == g) for g in names]

    def r2(i, p):
        return 1 - ((y[i] - p[i]) ** 2).sum() / ((y[i] - y[i].mean()) ** 2).sum()

    every, rng = np.arange(len(y)), np.random.default_rng(seed)
    gains = []
    for _ in range(4000):
        i = np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))])
        gains.append(r2(i, b) - r2(i, a))
    return dict(before=float(r2(every, a)), after=float(r2(every, b)), gain=float(r2(every, b) - r2(every, a)),
                ci95=np.percentile(gains, [2.5, 97.5]).tolist())  # fmt: skip


def difficulty(data):
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr

    items = [(c, i, z) for c, z in data for i, o in enumerate(c["options"]) if o["y"] is not None]
    y = np.array([c["options"][i]["y"] for c, i, _ in items])
    groups = np.array([c["task"]["id"] for c, _, _ in items])
    kind = np.array([c["options"][i]["edit"]["field"] for c, i, _ in items])
    simple = kernel([c["options"][i]["simple"] for c, i, _ in items])
    repeat = np.array([[z["scores"][1 + i], z["scores"][1 + i] - z["scores"][0]] for _, i, z in items])
    behaviour = kernel(repeat)
    shift = np.array([z["hidden"][1 + i].astype(float) - z["hidden"][0] for _, i, z in items])
    words = [sentence(c["options"][i]["edit"]) for c, i, _ in items]
    from sklearn.feature_extraction.text import TfidfVectorizer

    tfidf = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(words).toarray()

    def mix(base, extra):
        return [base] + [base + w * k for k in extra for w in (0.3, 1, 3)]

    def directions(order):
        return [kernel(shift[order, j]) for j in range(len(LAYERS))]

    same = np.arange(len(y))
    jobs = dict(
        simple=[simple],
        latent=mix(simple, directions(same)),
        both=mix(simple, [behaviour]),
        all=mix(simple + behaviour, directions(same)),
        only=directions(same),
        text=mix(simple, [kernel(tfidf)]),
    )
    rng = np.random.default_rng(7)
    for i in range(20):
        swap = same.copy()
        for f in np.unique(kind):
            at = np.flatnonzero(kind == f)
            swap[at] = rng.permutation(at)
        jobs[f"null{i}"] = mix(simple, directions(swap))
    done = Parallel(n_jobs=min(24, os.cpu_count()))(delayed(predict)(k, y, groups) for k in jobs.values())
    p = dict(zip(jobs, done, strict=True))
    null = [compare(y, groups, p["simple"], p[k])["gain"] for k in p if k.startswith("null")]
    violated = np.array([c["options"][i]["violated"] for c, i, _ in items])
    result = dict(
        edits=len(y), tasks=len(set(groups)), violated=int(violated.sum()),
        latent_only=compare(y, groups, p["simple"], p["only"]),
        simple_plus_latent=compare(y, groups, p["simple"], p["latent"]),
        simple_plus_text=compare(y, groups, p["simple"], p["text"]),
        simple_plus_behaviour=compare(y, groups, p["simple"], p["both"]),
        behaviour_plus_latent=compare(y, groups, p["both"], p["all"]),
        permuted_gains=null,
        repeat_vs_success=float(spearmanr(repeat[violated, 0], y[violated])[0]),
    )  # fmt: skip
    result["pass"] = result["simple_plus_latent"]["ci95"][0] > 0
    return result


def additivity(data):
    from scipy.stats import spearmanr

    layers = {}
    for j, layer in enumerate(LAYERS):
        explained, shuffled, ranks, sums, single = [], [], [], [], []
        for c, z in data:
            combos = c["combos"]
            if len(combos) < 10:
                continue
            h = z["hidden"][:, j].astype(float)
            n, rng = len(c["options"]), np.random.default_rng(3)
            d = h[1 : 1 + n] - h[0]
            joint = h[1 + n :] - h[0]
            total = (joint**2).sum(1)
            guess = np.array([d[s].sum(0) for s in combos])
            other = np.array([d[rng.choice([i for i in c["usable"] if i not in s] or s, len(s))].sum(0) for s in combos])
            explained.append(np.median(1 - ((joint - guess) ** 2).sum(1) / total))
            shuffled.append(np.median(1 - ((joint - other) ** 2).sum(1) / total))
            truth = z["scores"][1 + n :]
            alone = z["scores"][1 : 1 + n] - z["scores"][0]
            ranks.append(spearmanr(z["latent"][1 + n :, j], truth)[0])
            sums.append(spearmanr([alone[s].sum() for s in combos], truth)[0])
            single.append(spearmanr(z["latent"][1 : 1 + n, j], z["scores"][1 : 1 + n])[0])
        ranks, sums = np.nan_to_num(ranks), np.nan_to_num(sums)
        layers[layer] = dict(
            explained=interval(explained), other_requirements=interval(shuffled), latent_rank=interval(ranks),
            single_sum_rank=interval(sums), latent_minus_sum=interval(ranks - sums), one_edit_rank=interval(np.nan_to_num(single)),
        )  # fmt: skip
    best = max(layers, key=lambda k: layers[k]["latent_rank"]["mean"])
    ok = layers[best]["explained"]["mean"] >= 0.5 and layers[best]["latent_minus_sum"]["ci95"][0] > 0
    return dict(layers=layers, best_layer=best, **{"pass": bool(ok)})


def analyze():
    data = [(c, dict(np.load(RUN / f"{c['task']['id']}.npz"))) for c in cases()]
    for c, z in data:
        assert int(z["sets"]) == 1 + len(c["options"]) + len(c["combos"])
    zero = max(float(np.abs(z["latent"][0] - z["scores"][0]).max()) for _, z in data)
    n = np.array([int(z["sets"]) for _, z in data])
    t = np.array([z["seconds"] for _, z in data])
    summary = dict(
        tasks=len(data),
        usable=dict(median=float(np.median([len(c["usable"]) for c, _ in data]))),
        feasible_pairs=[c["counts"][2] for c, _ in data],
        feasible_triples=[c["counts"][3] for c, _ in data],
        unpatched_gap=zero,
        milliseconds_per_candidate=dict(text=float(1e3 * t[:, 0].sum() / n.sum()), latent=float(1e3 * t[:, 1].sum() / n.sum())),
        difficulty=difficulty(data),
        additivity=additivity(data),
    )  # fmt: skip
    write(RESULT / "check.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["extract", "analyze"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if a.command == "extract":
        extract(a.shard, a.shards)
    else:
        import json

        print(json.dumps(analyze(), indent=1))
