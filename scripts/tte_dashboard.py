"""Generate a portable Chinese results browser from audited TTE statistics only."""

import csv
import json
from collections import defaultdict
from pathlib import Path

from tgte.core import read
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS
from tgte.tte_pool import R
from tgte.tte_select import METHODS

METRICS = ("deviation", "moderate", "prediction_mae", "prediction_mse")
COSTS = (
    "target",
    "evaluation",
    "source_train",
    "source_test",
    "cal_base",
    "cal_edit",
    "test_base",
    "candidates",
)
NAMES = {
    "tte": "TTE",
    "absolute": "直接预测成功率",
    "structural": "仅结构特征的增量",
    "structural_shared": "仅结构特征，去个性化",
    "structural_unshared": "仅结构特征，去共享",
    "unshared": "去掉共享项",
    "shared": "去掉个性化项",
    "irt": "解释性 IRT",
    "target": "仅目标成功率",
    "target_delta": "仅目标非负增量",
    "random": "均匀随机",
    "parent": "沿用原题分数",
    "single_fit": "单源拟合外推",
    "mean_fit": "多源拟合平均",
    "direct": "直接搬用源选题",
    "source_mean": "源实测成功率平均",
    "delta_mean": "源实测增量平均",
    "probe_random": "随机试做",
    "probe_shared": "共享项排序后试做",
    "probe_direct": "单源排序后试做",
    "probe_mean": "多源排序后试做",
}


def triple(raw):
    return [round(v, 6) for v in [raw["point"], *raw["ci95"]]] if raw else None


def reduce_row(row):
    return [
        [row["cost_per_fold"][k] for k in COSTS],
        *[triple(row[m]) + triple(row["tte_minus"][m]) if m in row else None for m in METRICS],
    ]


def switching(rows):
    """Count changed edits and changes in distance, comparing the same test parent."""
    by_method = defaultdict(dict)
    for r in rows:
        group = (r["holdout"], r["k"], r["method"])
        key = r["model"], r["parent"]
        assert key not in by_method[group]
        by_method[group][key] = (int(r["j"]), float(r["deviation"]))
    stats = {}
    for (s, k, m), cases in by_method.items():
        if m == "tte":
            continue
        ref = by_method[s, k, "tte"]
        assert ref.keys() == cases.keys()
        stage = stats.setdefault(s, {}).setdefault(k, {})
        for key, (j, d) in cases.items():
            idx, dev = ref[key]
            assert j != idx or dev == d
            bucket = 0 if j == idx else 1 if dev < d else 2 if dev > d else 3
            for name in (key[0], "macro"):
                counts = stage.setdefault(name, {}).setdefault(m, [0, 0, 0, 0])
                counts[bucket] += 1
    return stats


def zero_reference(reference):
    """The all-zero diagnostic uses only retest scores, independent of the split and budget."""
    data = {}
    for model in ["macro", *ALIASES]:
        row = reference["family"][model]
        zero = row["forecasts"]["zero"]
        other = reference["agent"][model]
        assert row["cells"] == other["cells"] and row["zero_cells"] == other["zero_cells"]
        assert all(zero[m] == other["forecasts"]["zero"][m] for m in ("mae", "mse"))
        data[model] = dict(
            zeros=row["zero_cells"],
            total=row["cells"],
            mae=zero["mae"]["point"],
            mse=zero["mse"]["point"],
        )
    return data


def environment(env):
    raw = read(R / f"{env}-results.json")
    assert set(NAMES) == set(METHODS)
    data = {
        s: {
            a: {str(k): {m: reduce_row(raw[s]["budgets"][str(k)][a][m]) for m in NAMES} for k in BUDGETS}
            for a in ["macro", *ALIASES]
        }
        for s in SPLITS
    }
    transfer = read(R / f"{env}-transfer.json")
    coverage = read(R / f"{env}-coverage.json")
    data["zero"] = zero_reference(read(R / f"{env}-reference.json"))
    menus = {"macro": coverage["menus"]["all"], **coverage["models"]}
    data["unavailable"] = {
        a: [round(d["statistics"]["retest_no_moderate"]["point"] * d["pairs"]), d["pairs"]]
        for a, d in menus.items()
    }
    with (R / f"{env}-choices.csv").open(newline="") as f:
        data["switches"] = switching(csv.DictReader(f))
    for s, stages in read(R / f"{env}-decisions.json").items():
        for k, models in stages.items():
            for a, record in models.items():
                for key, counts in record["contrasts"].items():
                    if key.startswith("tte_minus_"):
                        assert data["switches"][s][k][a][key.removeprefix("tte_minus_")] == [
                            counts[x] for x in ("identical", "closer", "farther", "changed_tied")
                        ]
    fields = ["absolute", "delta", "gap", "rank", "both_zero"]
    data["transfer"] = {}
    for mode in ["first", "second", "sixteen"]:
        group = transfer[mode]
        rows = {**group["average"], **group["pairs"]}
        data["transfer"][mode] = {
            k: [
                *[triple(v[m]) for m in fields],
                v.get("counts", {}).get(
                    "variable", coverage["correlations"][mode].get(k, {}).get("variable")
                ),
            ]
            for k, v in rows.items()
        }
    data["defined"] = {
        mode: {k: x["defined"]["gap"] for k, x in row.items()}
        for mode, row in coverage["correlations"].items()
    }
    return data


def main():
    audit = read(R / "audit.json")
    assert audit["unique_seeds"] == 508800
    data = dict(
        web=environment("web"),
        alf=environment("alf"),
        names=NAMES,
        actions=audit["totals"]["actions"],
        episodes=audit["unique_seeds"],
    )
    template = Path(__file__).with_suffix(".html").read_text()
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    assert template.count("/* RESULT_DATA */") == 1
    page = template.replace("/* RESULT_DATA */", encoded)
    path = R / "index.html"
    path.write_text(page)
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
