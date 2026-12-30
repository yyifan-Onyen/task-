"""Reconcile physical costs and logical LETE budgets with identical edits shared across arms."""

from collections import Counter

from tgte.core import read, write
from tgte.lete_grpo import config
from tgte.lete_pool import SIZES, R
from tgte.lete_results import divide, training_cost


def budget():
    total = Counter()
    parts = {}
    per = {}
    for env in ("web", "alf"):
        report = read(R / (env + "-results.json"))
        per[env] = {}
        for s in SIZES:
            costs = report[s]["cost"]
            for k, c in costs.items():
                if k != "logical":
                    parts.setdefault(env + "-" + k, Counter()).update(c)
            by_arm = costs["logical"]
            n = 0
            online, train = Counter(), Counter()
            for j in range(3 if env == "web" else 1):
                name = f"lete{j}"
                x = by_arm[name]
                n += x["qualified"]
                online.update(x["online"])
                train.update(training_cost(config(env, s, name)))
            per[env][s] = dict(
                qualified=n,
                online=online,
                per_qualified=divide(online, n),
                table_and_training_per_qualified=divide(online + train + Counter(costs["table"]), n),
            )
    value = read(R / "value-results.json")
    screen = read(R / "alf-screen.json")
    for s in SIZES:
        for part in ("train_cost", "eval_cost"):
            parts.setdefault("value-" + part, Counter()).update(value[s][part])
        parts.setdefault("alf-screen", Counter()).update(screen[s]["cost"])
        for label in ("dev-" + s + "-prompt", "dev-" + s + "-lete0", "train-" + s + "-lete0"):
            for c in read(R / (label + "-cost.json")):
                parts.setdefault("web-table-choices", Counter()).update(c)
    for c in parts.values():
        total.update(c)
    assert total["episodes"] == 147424 + 24112 + 4960 + 3392 + 2944 + 12 * (52 * 16 + 120 * 8)
    write(R / "budget.json", dict(physical=parts, total=total, logical=per))
    print(total, total["seconds"] / 3600)


if __name__ == "__main__":
    budget()
