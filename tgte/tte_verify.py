"""Replay the released witnesses, separately from panel construction and inference."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from tgte.browser import Browser
from tgte.core import contains, digest, instruction, passes, product, write
from tgte.lete_house import unpack_edit
from tgte.lgte_audit import near_miss
from tgte.lgte_pool import options_for, purchase, search, supports
from tgte.linked import listed_order
from tgte.tte_panel import Panel
from tgte.tte_pool import R


def web(browser, m):
    task = m["task"]
    ranks, _ = search(browser, task)
    assert ranks == m["ranks"]
    summary = Counter()
    query = [[0, [task, None, 233], m["original_actions"]]]
    query.extend([0, [task, c["edit"], 233], c["actions"]] for c in m["choices"])
    original, *traces = browser.send(query)
    assert digest(original) == m["original_sha256"] and passes(task, purchase(original[-1]))
    for trace, c in zip(traces, m["choices"], strict=True):
        assert c["replay_sha256"] == digest(trace)
        edit = c["edit"]
        assert instruction(task, edit) in trace[0]["obs"]
        valid = [a for a in ranks if supports(a, edit)]
        assert valid == c["eligible"]
        o = purchase(trace[-1])
        assert o["asin"] == c["witness"] and passes(task, o, edit) and not passes(task, None, edit)
        assert any(not passes(task, listed_order(product(a), {}), edit) for a in ranks)
        for a in valid:
            assert passes(task, listed_order(product(a), options_for(edit)), edit)
        for j, e in enumerate(edit):
            assert near_miss(task, edit, o, j)
            if e["field"] in ("description", "features"):
                assert any(
                    f["page"] == e["field"]
                    and contains(f["obs"].split("[button] < Prev [button_]")[-1], e["value"])
                    for f in trace
                )
            summary[e["field"]] += 1
        summary.update(
            dict(
                constraints=len(edit),
                valid_in_search=len(valid),
                single_item=int(len(valid) == 1),
                two_constraints=int(len(edit) == 2),
                first_page=int(min(c["ranks"]) <= 10),
                original_first_valid=int(min(c["ranks"]) == min(ranks.values())),
            )
        )
    return summary


def alf(browser, m):
    task = m["task"]
    original = m["original_actions"]
    first = browser.send([[0, [task, None, 233], original]])[0]
    assert first[-1]["won"] and digest(first) == m["original_sha256"]
    summary = Counter()
    for c in m["choices"]:
        edit = c["edit"]
        ops = unpack_edit(task["id"], edit)[2]
        changed = ops != edit
        misses = [original] + [[a for a in c["actions"] if not a.startswith(op + " ")] for op in ops]
        if changed and ops:
            misses.append(next(d["actions"] for d in m["choices"] if d["edit"] == ops))
        # Replay every positive and negative in its own reset state.
        rows = browser.send([[0, [task, edit, 233], seq] for seq in [c["actions"]] + misses])
        assert digest(rows[0]) == c["replay_sha256"] and rows[0][-1]["won"]
        assert all(not states[-1]["won"] for states in rows[1:])
        assert len(misses) == c["negatives"]
        assert all(c["instruction"] in states[0]["obs"] and not states[0]["won"] for states in rows)
        assert first[0]["state_sha256"] == rows[0][0]["state_sha256"]
        summary.update(
            dict(
                misses=len(misses),
                changed_destination=int(changed),
                operations=len(ops),
                double_operation=int(len(ops) == 2),
            )
        )
        summary.update(ops)
    return summary


def check(part):
    env, menus = part
    total = Counter()
    with Browser("webshop" if env == "web" else "lete-alf") as browser:
        for m in menus:
            total.update((web if env == "web" else alf)(browser, m))
            total.update(
                dict(
                    parents=1,
                    edits=len(m["choices"]),
                    actions=len(m["original_actions"]) + sum(len(c["actions"]) for c in m["choices"]),
                )
            )
            print(m["task"]["id"], "replayed", flush=True)
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=["web", "alf"])
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    panel = Panel.open(args.env)
    menus = list(panel.menus.values())
    with ProcessPoolExecutor(args.workers) as pool:
        counters = pool.map(check, [(args.env, menus[j :: args.workers]) for j in range(args.workers)])
        total = sum(counters, Counter())
    write(R / f"{args.env}-verification.json", dict(stats=total, menus=digest(panel.menus)))
    print(total)
