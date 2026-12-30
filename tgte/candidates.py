"""Generate a common menu from a public query, then audit proposed edits separately."""

import re
from collections import defaultdict

from tgte.core import K, contains, digest, instruction, meets, norm, order, passes, product
from tgte.solve import outcome

COST = {"max_cents": 0, "title": 0, "option": 1, "features": 2, "description": 2}
DETAIL = ("features", "description")


def search(browser, task, order_fn=order):
    # The menu cannot depend on the sampled traces, even indirectly through query selection.
    query = "search[" + " ".join(task["terms"]) + "]"
    actions = [query] + ["click[next >]"] * 4
    frames = browser.send([[0, [task, None, 233], actions]])[0]
    routes = {}
    for page, f in enumerate(frames[1:], 1):
        for asin in re.findall(r"\[button\] ([0-9A-Z]{10}) \[button_\]", f["obs"]):
            if passes(task, order_fn(product(asin), {})):
                routes[asin] = actions[:page] + [f"click[{asin.lower()}]"]
    return routes


def offers(task, routes, limit=6, order_fn=order):
    raw = defaultdict(dict)
    for asin in routes:
        p = product(asin)
        o = order_fn(p, {})
        cents = o["cents"]
        if cents < task["below"] - 1:
            raw["max_cents"][cents] = dict(field="max_cents", value=cents)
        for word in p["Attributes"]:
            text = norm(word)
            if not re.fullmatch(r"[a-z]{2,16}(?: [a-z]{2,16}){1,3}", text):
                continue
            if contains(task["original"], text):
                continue
            for field in ("title", *DETAIL):
                if contains(o[field], text) and (field == "title" or not contains(o["title"], text)):
                    raw[field][text] = dict(field=field, value=text)
        for name, options in (p.get("options") or {}).items():
            if name.lower() not in ("color", "size", "flavor name", "material"):
                continue
            for val in options:
                if name.lower() == "color" and val not in (
                    "black",
                    "white",
                    "blue",
                    "red",
                    "silver",
                    "gold",
                    "green",
                    "pink",
                    "purple",
                    "orange",
                    "gray",
                    "yellow",
                    "brown",
                    "transparent",
                    "clear",
                ):
                    continue
                if name.lower() == "size" and not re.fullmatch(r"[0-9]+[x-][0-9a-z]+", val):
                    continue
                if re.fullmatch(r"[a-zA-Z0-9 /.-]{2,24}", val) and not re.search(
                    r"[a-z0-9]{10}", val, re.I
                ):
                    raw["option"][name, val] = dict(field="option", key=name.lower(), value=val)
    # Sample across fields, independently of old outcomes. Same public values for all arms.
    menu = []
    for field in COST:
        values = sorted(raw[field].values(), key=lambda e: digest([task["id"], e]))
        menu.extend(values[:limit])
    return sorted(menu, key=lambda e: digest([e, task["id"]]))


def supports(asin, edit):
    p = product(asin)
    if edit["field"] == "option":
        return any(
            k.lower() == edit["key"] and edit["value"] in vals
            for k, vals in (p.get("options") or {}).items()
        )
    return meets(order(p, {}), edit)


def seen(row, edit):
    """First observation containing the actual field of the final item, before purchase."""
    asin = row["frames"][-1]["asin"]
    p = product(asin)
    field = edit["field"]
    for i, f in enumerate(row["frames"][:-1]):
        if f["page"] == "search_results" and field in ("title", "max_cents"):
            block = re.search(r"\[button\] " + asin + r" \[button_\]\n([^\n]*)\n([^\n]*)", f["obs"])
            if block and contains(
                block[1 if field == "title" else 2], p["Title" if field == "title" else "Price"]
            ):
                return i
        if f["asin"] != asin:
            continue
        if f["page"] == field and field in DETAIL and "[button] < Prev [button_]" in f["obs"]:
            return i
        if f["page"] == "item_page":
            if field in ("title", "max_cents") and contains(
                f["obs"], p["Title" if field == "title" else "Price"]
            ):
                return i
            if field == "option" and "\n" + edit["key"] + "\n" in f["obs"].lower():
                return i
    return None


def evidence(task, rows, edit):
    wins = [r for r in rows if r["ok"]]
    failed = [outcome(r["frames"][-1]) for r in rows if not r["ok"] and r["frames"][-1]["done"]]
    fields = [seen(r, edit) for r in wins]
    available = [True] * len(wins)
    if task.get("navigation") == "verify-v2" and edit["field"] == "option":
        # A non-existent option is outside Phi(o), not missed evidence.
        available = [
            edit["key"] in {k.lower() for k in (product(r["frames"][-1]["asin"]).get("options") or {})}
            for r in wins
        ]
    excluded = [r["repeat"] for r in wins if not meets(outcome(r["frames"][-1]), edit)]
    if edit["field"] == "max_cents":
        errors = sum(o["cents"] >= task["below"] for o in failed)
    elif edit["field"] == "option":
        errors = 0  # seed tasks have no required selection
    else:
        errors = sum(
            (
                any(not meets(o, dict(field="phrase", value=v)) for v in task["terms"])
                or (
                    task.get("navigation") == "verify-v2"
                    and "title" in task
                    and not contains(o["title"], task["title"])
                )
            )
            for o in failed
        )
    return dict(
        first_observed=fields,
        wins=[r["repeat"] for r in wins],
        decision_steps=[len(r["steps"]) for r in wins],
        excluded=excluded,
        q=len(excluded) / len(wins) if wins else None,
        cost=COST[edit["field"]],
        u=sum(first is None and exists for first, exists in zip(fields, available, strict=True)) / len(wins)
        if wins
        else None,
        available=available,
        errors=errors,
        expected_action={
            "features": "click[features]",
            "description": "click[description]",
            "option": "choose an option",
            "title": "compare titles",
            "max_cents": "compare displayed prices",
        }[edit["field"]],
    )


def verify(browser, task, rows, routes, edit):
    facts = evidence(task, rows, edit)
    accepted = [a for a in routes if supports(a, edit)]
    info = dict(edit=edit, **facts, eligible_in_search=accepted, valid=False)
    if not facts["q"]:
        return dict(**info, reason="no_old_solution_invalidated")
    failed = []
    for asin in accepted:
        if not any(
            r["ok"] and r["frames"][-1]["asin"] != asin and r["repeat"] in facts["excluded"] for r in rows
        ):
            continue
        actions = routes[asin].copy()
        if edit["field"] == "option":
            actions.append("click[" + edit["value"].lower() + "]")
        if edit["field"] in DETAIL:
            actions.extend(["click[" + edit["field"] + "]", "click[< prev]"])
        actions.append("click[buy now]")
        assert len(actions) <= K
        frames = browser.send([[0, [task, edit, 233], actions]])[0]
        if (
            frames[-1]["asin"] != asin
            or not passes(task, outcome(frames[-1]), edit)
            or instruction(task, edit) not in frames[0]["obs"]
        ):
            failed.append(asin)
            continue
        if edit["field"] in DETAIL:
            body = frames[-3]["obs"].split("[button] < Prev [button_]")[-1]
            if frames[-3]["page"] != edit["field"] or not contains(body, edit["value"]):
                failed.append(asin)
                continue
        assert not passes(task, None, edit)
        assert any(
            passes(task, outcome(r["frames"][-1])) and not passes(task, outcome(r["frames"][-1]), edit)
            for r in rows
        )
        info.update(
            valid=True, witness=asin, actions=actions, replay_sha256=digest(frames), unreachable=failed
        )
        return info
    return dict(**info, reason="unverified_reachability", unreachable=failed)
