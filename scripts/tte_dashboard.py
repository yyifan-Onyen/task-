"""Generate a portable Chinese results browser from audited TTE statistics only."""

import json
from pathlib import Path

from tgte.core import read
from tgte.tte_panel import ALIASES, BUDGETS, SPLITS
from tgte.tte_pool import R
from tgte.tte_select import METHODS

METRICS = ("deviation", "moderate", "prediction_mae")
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
    "target": "仅用目标数据",
    "target_delta": "仅用目标数据学增量",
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
    fields = ["absolute", "delta", "gap", "rank", "both_zero"]
    data["transfer"] = {}
    for mode in ["first", "second", "sixteen"]:
        group = transfer[mode]
        rows = {**group["average"], **group["pairs"]}
        data["transfer"][mode] = {
            k: [*[triple(v[m]) for m in fields], v.get("counts", {}).get("variable")]
            for k, v in rows.items()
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
