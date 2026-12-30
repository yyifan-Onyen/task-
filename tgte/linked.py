"""Public LinkTask WebShop interface and binary scorer (also used in Python 3.8)."""

from decimal import Decimal

from tgte.core import evidence, instruction, passes, product
from tgte.native import WebShop


def upper_price(p):
    # Some WebShop ranges are descending. Archived TGTE runs used the last endpoint.
    amounts = [Decimal(s.strip().lstrip("$")) for s in p["Price"].split(" to ")]
    return round(max(amounts) * 100)


def listed_order(p, options):
    return dict(asin=p["asin"], cents=upper_price(p), options=options, **evidence(p))


def money(cents):
    return "${}.{:02d}".format(cents // 100, cents % 100)


def question(spec):
    lines = ["Buy these items in order. Purchases are final."]
    for i, t in enumerate(spec["tasks"], 1):
        lines.append("Item {}. {}".format(i, instruction(t)))
    if "total" in spec:
        lines.append("The total listed price of all items must be at most {}.".format(money(spec["total"])))
    if "caps" in spec:
        for i, cap in enumerate(spec["caps"], 1):
            lines.append("Item {} must cost at most {}.".format(i, money(cap)))
    if spec.get("cheaper"):
        lines.append("Item 2 must cost strictly less than item 1.")
    return "\n".join(lines)


def grade(spec, orders):
    """The verifier has no search results or reference product IDs."""
    tasks = spec["tasks"]
    if len(orders) != len(tasks):
        return "incomplete"
    if not all(passes(t, o) for t, o in zip(tasks, orders)):
        return "wrong_item"
    costs = [o["cents"] for o in orders]
    if "total" in spec and sum(costs) > spec["total"]:
        return "over_total"
    if "caps" in spec and any(c > cap for c, cap in zip(costs, spec["caps"])):
        return "over_item_cap"
    if spec.get("cheaper") and costs[1] >= costs[0]:
        return "not_cheaper"
    return "success"


def score(spec, frames):
    purchases = [f["purchase"] for f in frames if f.get("purchase")]
    orders = [listed_order(product(p["asin"]), p["options"]) for p in purchases]
    assert [o["cents"] for o in orders] == [p["cents"] for p in purchases]
    return grade(spec, orders)


class LinkedShop(WebShop):
    """One native session per item. The transition costs only the Buy Now action."""

    def reset(self, spec, edit, seed):
        assert edit is None
        self.spec = spec
        self.goal = question(spec)
        self.seed = seed
        self.bought = []
        return self.page(self.start_item(), None)

    def start_item(self):
        i = len(self.bought)
        return super().reset(self.spec["tasks"][i], None, self.seed + i)

    def page(self, frame, purchase):
        i = len(self.bought)
        cart = [
            "{}. {} ({}) {}".format(j, product(p["asin"])["Title"], p["asin"], money(p["cents"]))
            for j, p in enumerate(self.bought, 1)
        ]
        lines = [self.goal, "Purchased: " + ("\n".join(cart) if cart else "none")]
        if not frame["done"]:
            lines.append("Now buying item {} of {}.".format(i + 1, len(self.spec["tasks"])))
            text = instruction(self.spec["tasks"][i])
            before, sep, body = frame["obs"].partition(text)
            lines.append(body.strip() if sep else before)
        else:
            lines.append("Finished shopping.")
        return dict(frame, obs="\n".join(lines), purchase=purchase)

    def step(self, action):
        frame = super().step(action)
        purchase = None
        if frame["done"]:
            purchase = dict(
                asin=frame["asin"],
                options=frame["options"],
                native=frame["native"],
                cents=upper_price(product(frame["asin"])),
            )
            self.bought.append(purchase)
            if len(self.bought) < len(self.spec["tasks"]):
                frame = self.start_item()
        return self.page(frame, purchase)
