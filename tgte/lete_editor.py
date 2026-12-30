"""One-token constrained Qwen editors, table lookup rewards and greedy selection."""

import argparse
import gzip
import json
import random
import string
import time
from functools import lru_cache

import torch

from tgte.core import digest, instruction, read, sentence, write
from tgte.lete_grpo import config, load_base, paths, train
from tgte.lete_pool import SEED, R, frozen


@lru_cache(None)
def data(env):
    name = "verified.json.gz" if env == "web" else "alf-verified.json.gz"
    with gzip.open(R / name, "rt") as f:
        menus = json.load(f)
    split = read(R / ("split.json" if env == "web" else "alf-split.json"))
    assert len(set(sum(split.values(), []))) == len(menus) == sum(map(len, split.values()))
    return menus, split


def reward(scores, j, history, tau):
    if j < 0 or j >= len(scores) or j in history:
        return 0.0
    return 1 - abs(scores[j] / 8 - tau) / max(tau, 1 - tau)


def best(history, tau):
    return min(history, key=lambda pair: abs(pair[1] / 8 - tau))[0]


def codes(tok):
    items = []
    for a in ("", *string.ascii_uppercase):
        for b in string.ascii_uppercase:
            ids = tok.encode(" " + a + b, add_special_tokens=False)
            if len(ids) == 1:
                items.append((a + b, ids[0]))
    assert len(set(x[1] for x in items)) == len(items)
    return items


def make_menu(tok, items, m, tau):
    task = m["task"]
    if "terms" in task:
        question = instruction(task)
        atoms = [sentence(e) for e in m["menu"]]
    else:
        question = task["original"]
        atoms = [
            dict(clean="Clean the object.", heat="Heat the object.", cool="Cool the object.")[e]
            for e in m["menu"]
        ]
    n = len(m["choices"])
    assert n <= len(items)
    order = sorted(range(n), key=lambda j: digest([SEED, task["id"], j]))
    labels = [None] * n
    lines = []
    for k, j in enumerate(order):
        labels[j] = items[k]
        lines.append(labels[j][0] + "=" + "+".join(str(i + 1) for i in m["choices"][j]["ids"]))
    text = "Original task: " + question + "\nAdditional requirements:\n"
    text += "\n".join(f"{j + 1}. {a}" for j, a in enumerate(atoms))
    text += "\nValid codes: " + ", ".join(lines)
    system = (
        "Select an untried edit so an agent succeeds on the edited task as close as possible to "
        f"{int(tau * 8)} out of 8 attempts. Each code adds the indicated requirements to the original task. "
        "After a low score try easing a requirement, after a high score try making it harder. Reply with one code."
    )
    return system, text, labels


def encode(tok, menu, hist, feedback):
    system, text, labels = menu
    tried = {j for j, y in hist}
    previous = ", ".join(labels[j][0] + (f" ({y}/8 successes)" if feedback else "") for j, y in hist)
    text += "\nTried: " + (previous or "none")
    prompt = (
        tok.apply_chat_template(
            [dict(role="system", content=system), dict(role="user", content=text)],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        + "Code:"
    )
    ids = tok.encode(prompt, add_special_tokens=False)
    return ids, [v if j not in tried else -1 for j, (_, v) in enumerate(labels)]


def batches(inputs, cap=3000):
    batch = []
    for i in sorted(range(len(inputs)), key=lambda i: len(inputs[i][0])):
        if batch and (len(batch) + 1) * len(inputs[i][0]) > cap:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def pad(tok, rows, dev):
    n = max(map(len, rows))
    x = torch.tensor([[tok.pad_token_id] * (n - len(r)) + r for r in rows], device=dev)
    mask = torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows], device=dev)
    return dict(input_ids=x, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0))


def logits(model, tok, inputs, batch):
    arguments = pad(tok, [inputs[i][0] for i in batch], model.device)
    pred = model(**arguments, use_cache=False, logits_to_keep=1).logits[:, 0].float()
    n = max(len(inputs[i][1]) for i in batch)
    idx = torch.tensor([inputs[i][1] + [-1] * (n - len(inputs[i][1])) for i in batch], device=pred.device)
    return pred.gather(1, idx.clamp(min=0)).masked_fill(idx < 0, -torch.inf)


def editor_step(model, tok, trainer, inputs, values):
    rewards = []
    entropy = 0.0
    for batch in batches(inputs):
        scores = logits(model, tok, inputs, batch)
        logp = scores.log_softmax(1)
        prob = logp.detach().exp()
        actions = torch.multinomial(prob, 8, replacement=True)
        picked = logp.gather(1, actions)
        r = torch.tensor(
            [[values[i][j] for j in js] for i, js in zip(batch, actions.tolist(), strict=True)],
            device=picked.device,
            dtype=torch.float32,
        )
        rewards.extend(r.tolist())
        entropy -= (prob * logp.detach().nan_to_num()).sum().item()
        adv = trainer.advantage(r)
        loss = trainer.loss(picked.reshape(-1, 1), adv.reshape(-1, 1))
        (loss * (len(batch) / len(inputs))).backward()
    grad = trainer.step()
    return dict(
        grad=grad,
        reward=sum(map(sum, rewards)) / (8 * len(inputs)),
        informative=sum(len(set(g)) > 1 for g in rewards),
        entropy=entropy / len(inputs),
        input_tokens=sum(len(x[0]) for x in inputs),
        output_tokens=len(inputs) * 8,
    )


def prepare(env, ids, tok, tau):
    menus, _ = data(env)
    labels = codes(tok)
    return {i: make_menu(tok, labels, menus[i], tau) for i in ids}


def task_ids(c):
    return sorted(data(c["env"])[1]["train"], key=lambda i: digest([SEED, "subset", i]))[: c["n"]]


def learn(c, model, tok, trainer):
    ids = task_ids(c)
    ys = read(R / (c["env"] + "-table.json"))[c["size"]]["wins"]
    menus = prepare(c["env"], ids, tok, c["tau"])
    rng = random.Random(c["seed"])
    model.train()
    for _ in range(64):
        start = time.monotonic()
        inputs, values = [], []
        for i in rng.sample(ids, 8):
            row = ys[i]
            tried = rng.sample(range(len(row)), rng.randrange(c["tries"]))
            hist = [[j, row[j]] for j in tried]
            inputs.append(encode(tok, menus[i], hist, c["feedback"]))
            values.append([reward(row, j, tried, c["tau"]) for j in range(len(row))])
        yield dict(**editor_step(model, tok, trainer, inputs, values), seconds=time.monotonic() - start)


@torch.no_grad()
def choose(model, tok, menus, histories, feedback):
    start = time.monotonic()
    model.eval()
    ids = list(histories)
    inputs = [encode(tok, menus[i], histories[i], feedback) for i in ids]
    out = {}
    for batch in batches(inputs, 7000):
        scores = logits(model, tok, inputs, batch)
        for k, j in zip(batch, scores.argmax(1).tolist(), strict=True):
            assert inputs[k][1][j] >= 0
            out[ids[k]] = j
    cost = dict(
        input_tokens=sum(len(x[0]) for x in inputs),
        output_tokens=len(inputs),
        seconds=time.monotonic() - start,
    )
    return out, cost


def apply_adapter(model, c):
    from peft import PeftModel

    folder, target = paths(c)
    assert target.exists()
    return PeftModel.from_pretrained(model, folder / "adapter", is_trainable=False).eval()


def simulate(size, run, part):
    ys = read(R / "web-table.json")[size]["wins"]
    ids = data("web")[1][part]
    model, tok = load_base(size)
    if run != "prompt":
        model = apply_adapter(model, config("web", size, run))
    menus = prepare("web", ids, tok, 0.5)
    history = {i: [] for i in ids}
    costs = []
    for _ in range(2):
        actions, cost = choose(model, tok, menus, history, True)
        costs.append(cost)
        for i, j in actions.items():
            history[i].append([j, ys[i][j]])
    chosen = {i: best(h, 0.5) for i, h in history.items()}
    y = [ys[i][j] for i, j in chosen.items()]
    out = dict(
        history=history,
        chosen=chosen,
        error=sum(abs(w / 8 - 0.5) for w in y) / len(y),
        moderate=sum(2 <= w <= 6 for w in y) / len(y),
    )
    frozen(R / f"{part}-{size}-{run}.json", out)
    write(R / f"{part}-{size}-{run}-cost.json", costs)
    print(size, run, part, out["error"], out["moderate"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=("web", "alf", "dev", "train"))
    p.add_argument("size")
    p.add_argument("run")
    a = p.parse_args()
    if a.env in ("dev", "train"):
        simulate(a.size, a.run, a.env)
    else:
        train(config(a.env, a.size, a.run), learn)
