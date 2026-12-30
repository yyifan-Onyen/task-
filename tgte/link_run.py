"""Fresh model rollouts on public LinkTask variants. No access to witnesses in the prompt."""

import argparse
import fcntl
import time

from tgte.browser import Browser
from tgte.core import TEMPERATURE, K, N, digest, load_spec, read, write
from tgte.link_pool import RESULT, RUN
from tgte.linked import score
from tgte.solve import BROWSING, Model, action, model_info, prompt

SYSTEM = (
    "Complete the shopping list in this simulated store, one item at a time in the given order. "
    "Reply with exactly one action and no other text. On each search page type search[keywords] "
    "with a concise query for the current item. The Search field accepts text, so click[Search] has no effect. "
    "Use click[button text] on subsequent pages. Copy the code of a product link to open it. "
    "Buttons and options are marked on each page. Choose requested options by clicking their values. "
    "Check all requirements before committing. If a total budget is given, plan for the remaining items "
    "and compare listed prices. click[Buy Now] permanently buys this item and opens a new search page "
    "for the next item or ends the session after the final purchase. Finish within the action limit."
)


def jobs_for(pool, policy, only=None):
    for spec in sorted(pool["variants"], key=lambda s: s["arm"]):
        if only and spec["arm"] != only:
            continue
        for i in range(N):
            key = ["linktask", pool["name"], policy, spec, i]
            yield dict(spec=spec, repeat=i, seed=int(digest(key)[:8], 16), limit=K * len(spec["tasks"]))


def render(row, tok, native_chat=False):
    # The complete shopping list and receipts remain on the current page even
    # when the oldest turns have to be dropped to fit the context window.
    for offset in range(len(row["frames"])):
        view = dict(
            task={"navigation": "verify-v2"}, frames=row["frames"][offset:], steps=row["steps"][offset:]
        )
        text = prompt(
            view, system=SYSTEM, limit=row["limit"] - offset, chat_tokenizer=tok if native_chat else None
        )
        if len(text) < 30000 or len(tok.encode(text)) < 32720:
            return text
    raise ValueError("A single observation exceeds the context window")


def rollout(model, browser, jobs, native_chat=False, first_slot=0):
    starts = browser.send([[first_slot + i, [j["spec"], None, j["seed"]], []] for i, j in enumerate(jobs)])
    rows = [dict(**j, frames=f, steps=[]) for j, f in zip(jobs, starts, strict=True)]
    for turn in range(max(j["limit"] for j in jobs)):
        active = [i for i, r in enumerate(rows) if turn < r["limit"] and not r["frames"][-1]["done"]]
        if not active:
            break
        calls = model.generate(
            [render(rows[i], model.tok, native_chat) for i in active],
            [[jobs[i]["seed"], turn] for i in active],
        )
        for i, call in zip(active, calls, strict=True):
            rows[i]["steps"].append(dict(**call, action=action(call["raw"])))
        states = browser.send([[first_slot + i, None, [rows[i]["steps"][-1]["action"]]] for i in active])
        for i, f in zip(active, states, strict=True):
            rows[i]["frames"].extend(f)
    for r in rows:
        r["result"] = score(r["spec"], r["frames"])
    return rows


def execute(name, policy, shard, shards, batch, only=None):
    info = model_info(policy)
    pool = load_spec(RESULT / name / "frozen.json")
    jobs = list(jobs_for(pool, policy, only))
    if not jobs:
        raise ValueError("No matching variants")
    out = RUN / name / policy
    out.mkdir(parents=True, exist_ok=True)
    pending = []
    for start in range(0, len(jobs), batch):
        if start // batch % shards != shard:
            continue
        file = out / f"{start:05}.json"
        chunk = jobs[start : start + batch]
        key = digest([info, TEMPERATURE, SYSTEM, BROWSING, chunk])
        if file.exists():
            if read(file)["key"] != key:
                raise RuntimeError(f"Different run already exists in {file}")
            continue
        pending.append((file, chunk, key))
    if not pending:
        return
    with Browser("linktask") as browser:
        model = Model(info)
        for file, chunk, key in pending:
            # A faster card can join another policy without duplicating live batches.
            with file.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if file.exists():
                    if read(file)["key"] != key:
                        raise ValueError(f"Different experiment at {file}")
                    continue
                start = time.monotonic()
                # At 32B only ~63k KV tokens fit. Keep each variant's eight
                # repeats together and preserve slot IDs for native replay.
                micro = N if policy == "32b" else len(chunk)
                rows = []
                for offset in range(0, len(chunk), micro):
                    rows.extend(
                        rollout(model, browser, chunk[offset : offset + micro], policy == "granite", offset)
                    )
                    if micro < len(chunk):
                        print(
                            file,
                            "completed",
                            len(rows),
                            "of",
                            len(chunk),
                            f"{time.monotonic() - start:.1f}s",
                            flush=True,
                        )
                seconds = time.monotonic() - start
                write(
                    file,
                    dict(phase=name, model=info, key=key, seconds=seconds, microbatch=micro, rows=rows),
                )
                print(
                    file,
                    rows[0]["spec"]["arm"],
                    sum(r["result"] == "success" for r in rows),
                    "/",
                    len(rows),
                    f"{seconds:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("policy")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--only")
    a = p.parse_args()
    if not 0 <= a.shard < a.shards or a.batch <= 0:
        p.error("Invalid batch or shard")
    execute(a.name, a.policy, a.shard, a.shards, a.batch, a.only)
