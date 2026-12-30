"""Matched WebShop solver training on original or original+LETE tasks, with native rewards."""

import argparse
import random
import time
from collections import Counter

import torch

from tgte.browser import Browser
from tgte.core import TEMPERATURE, digest, read, write
from tgte.lete_editor import batches, data, pad
from tgte.lete_eval import variant
from tgte.lete_grpo import adapter_id, config, paths, train
from tgte.lete_pool import R, W
from tgte.lete_solve import execute
from tgte.lete_table import checked_batch
from tgte.solve import jobs_for, model_info, rollout


def schedule(seed, ids):
    rng = random.Random(seed)
    tasks = list(ids)
    rng.shuffle(tasks)
    assert len(tasks) == 102
    tasks += rng.sample(ids, 2)
    return list(zip(tasks[::2], tasks[1::2], strict=True))


class Online:
    def __init__(self, model, tok):
        from tgte.lete_decode import Decoder

        self.tok = tok
        self.decoder = Decoder(model.eval(), tok, batch=16, pages=192)

    def start(self, jobs, seed):
        self.decoder.reset()
        self.slots = {r["seed"]: i for i, r in enumerate(jobs)}
        assert len(self.slots) == 16
        self.gen = torch.Generator(device=self.decoder.device).manual_seed(seed)
        self.prefix = {i: [] for i in range(16)}

    def sample(self, slots, inputs, reset=False):
        from tgte.lete_decode import CacheCapacity

        d = self.decoder
        if reset or any(
            ids[: len(self.prefix[i])] != self.prefix[i] for i, ids in zip(slots, inputs, strict=True)
        ):
            d.reset()
            self.prefix = {i: [] for i in range(16)}
        pieces = [ids[len(self.prefix[i]) :] for i, ids in zip(slots, inputs, strict=True)]
        try:
            output = d.act(slots, pieces, TEMPERATURE, 48, self.gen)
        except CacheCapacity:
            if not reset:
                return self.sample(slots, inputs, True)
            if len(slots) == 1:
                raise
            mid = len(slots) // 2
            return self.sample(slots[:mid], inputs[:mid], True) | self.sample(
                slots[mid:], inputs[mid:], True
            )
        for i, ids in zip(slots, inputs, strict=True):
            self.prefix[i] = ids + output[i][:-1]
            assert d.lens[i] == len(self.prefix[i])
        return output

    def generate(self, prompts, keys):
        slots = [self.slots[k[0]] for k in keys]
        inputs = self.tok(prompts, add_special_tokens=False)["input_ids"]
        outputs = self.sample(slots, inputs)
        return [
            dict(
                raw=self.tok.decode(outputs[i], skip_special_tokens=True),
                ids=outputs[i],
                context=list(ids),
                input_tokens=len(ids),
                output_tokens=len(outputs[i]),
            )
            for i, ids in zip(slots, inputs, strict=True)
        ]


def spans(steps):
    # Reuse a single forward pass for successive actions only when their prefixes match exactly.
    ids, positions = [], []
    for s in steps:
        x = s["context"]
        if x[: len(ids)] != ids:
            yield ids, positions
            positions = []
        positions.extend(range(len(x) - 1, len(x) + len(s["ids"]) - 1))
        ids = x + s["ids"]
    if ids:
        yield ids, positions


def update(model, tok, trainer, rows):
    rewards = torch.tensor([r["ok"] for r in rows], dtype=torch.float32, device=model.device)
    adv = trainer.advantage(rewards)
    items = []
    total = sum(step["output_tokens"] for r in rows for step in r["steps"])
    for row, a in zip(rows, adv.tolist(), strict=True):
        if a == 0:
            continue
        chunks = list(spans(row["steps"]))
        assert sum(len(p) for x, p in chunks) == sum(s["output_tokens"] for s in row["steps"])
        items.extend((x, p, a) for x, p in chunks)
    model.train()
    lm = model.get_base_model()
    for batch in batches(items, 3400):
        inputs = pad(tok, [items[i][0] for i in batch], model.device)
        n = inputs["input_ids"].shape[1]
        selectors = [
            (k, pos + n - len(items[i][0]), items[i][2]) for k, i in enumerate(batch) for pos in items[i][1]
        ]
        b, p, a = zip(*selectors, strict=True)
        b = torch.tensor(b, device=model.device)
        p = torch.tensor(p, device=model.device)
        target = inputs["input_ids"][b, p + 1]
        hidden = lm.model(**inputs, use_cache=False).last_hidden_state[b, p]
        logits = lm.lm_head(hidden).float() / TEMPERATURE
        logp = logits.log_softmax(1).gather(1, target[:, None])
        loss = trainer.loss(logp, torch.tensor(a, device=model.device)[:, None])
        (loss * (len(a) / total)).backward()
    grad = trainer.step()
    return dict(
        reward=rewards.mean().item(),
        grad=grad,
        informative=int((adv.reshape(-1, 8) != 0).any(1).sum().item()),
        input_tokens=sum(s["input_tokens"] for r in rows for s in r["steps"]),
        output_tokens=total,
    )


def learn(c, model, tok, trainer):
    menus, split = data("web")
    pairs = schedule(c["seed"], split["train"])
    edits = read(R / f"train-{c['size']}-lete0.json")["chosen"]
    assert set(edits) == set(split["train"])
    folder, _ = paths(c)
    agent = Online(model, tok)
    with Browser() as browser:
        for step, (left, right) in enumerate(pairs):
            start = time.monotonic()
            v = [
                variant("web", menus[left], None),
                variant("web", menus[right], edits[right] if c["mix"] else None),
            ]
            phase = f"train-{c['seed']}-{step}"
            jobs = list(jobs_for(v, phase, c["size"]))
            seed = int(digest([c["seed"], step])[:8], 16)
            agent.start(jobs, seed)
            model.eval()
            rows = rollout(agent, browser, jobs)
            row = update(model, tok, trainer, rows)
            for r in rows:
                for s in r["steps"]:
                    del s["context"]
            write(folder / "episodes" / f"{step:02}.json", dict(seed=seed, rows=rows))
            yield dict(**row, parents=[left, right], seconds=time.monotonic() - start)


def assess(c):
    folder, target = paths(c)
    dest = R / "value" / c["size"] / (c["run"] + ".json")
    sha = adapter_id(folder / "adapter")
    assert read(target)["adapter_sha256"] == sha
    if dest.exists():
        assert read(dest)["adapter_sha256"] == sha
        return
    info = model_info(c["size"])
    info.update(
        adapter=str((folder / "adapter").resolve()),
        adapter_sha256=sha,
        policy=f"{c['size']}-value-{c['seed']}",
    )
    menus, split = data("web")
    edits = read(R / "evaluation/web/locked.json")[c["size"]]["lete0"]
    ids = split["test"]
    stage = "value"
    label = c["size"] + "-" + c["run"]
    blocks = []
    for group in ("original", "edited"):
        for k in range(0, len(ids), 20):
            blocks.append(
                (
                    f"{group}-{k:02}",
                    [
                        variant("web", menus[i], edits[i] if group == "edited" else None)
                        for i in ids[k : k + 20]
                    ],
                )
            )
    execute(label, stage, blocks, info)
    scores = {"original": {}, "edited": {}}
    cost = Counter()
    for name, v in blocks:
        wins, measured = checked_batch(W / stage / label / (name + ".json"), info, v, stage)
        cost.update(measured)
        scores[name.split("-")[0]].update({x["task"]["id"]: w for x, w in zip(v, wins, strict=True)})
    assert all(len(a) == 60 for a in scores.values())
    write(dest, dict(config=c, adapter_sha256=sha, scores=scores, cost=cost))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "eval"))
    p.add_argument("size")
    p.add_argument("run")
    a = p.parse_args()
    c = config("solver", a.size, a.run)
    if a.mode == "train":
        train(c, learn)
    else:
        assess(c)
