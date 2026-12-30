"""Audit the archived LETE paired outcomes and describe their selection-conditioned transfer."""

import argparse
import csv
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from tgte.core import digest, read, write
from tgte.tte_pool import SEED, R, load_gzip


def pilot(local=False):
    panels = load_gzip("results/lete/verified.json.gz")
    table = read("results/lete/web-table.json")
    screen = read("results/lgte/selection.json")["screen"]
    attempts = defaultdict(dict)
    with open("results/lgte/episodes.csv") as f:
        for r in csv.DictReader(f):
            if r["stage"] != "screen":
                continue
            d = attempts[r["policy"], r["task"]]
            assert int(r["repeat"]) not in d and r["variant"] == "0"
            d[int(r["repeat"])] = int(r["ok"])
    ids = list(table["4b"]["wins"])
    assert (
        set(ids)
        == set(table["8b"]["wins"])
        == set(sum((read("results/lete/split.json")[s] for s in ["train", "dev"]), []))
    )
    if local:
        from tgte.lete_solve import table_blocks
        from tgte.lete_table import W as archive
        from tgte.lete_table import checked_batch
        from tgte.lgte_pool import records
        from tgte.solve import model_info

        for size in ["4b", "8b"]:
            policy = size + "-lora"
            data, _ = records("screen", policy)
            actual = defaultdict(list)
            for i in ids:
                rows = data[i, digest(None)]
                assert all(row["task"] == panels[i]["task"] for row in rows)
                assert {r["repeat"]: int(r["ok"]) for r in rows} == attempts[policy, i]
            for stage in ["table", "extra"]:
                for name, variants in table_blocks(stage):
                    vals, _ = checked_batch(
                        archive / stage / size / (name + ".json"), model_info(policy), variants, stage
                    )
                    for v, val in zip(variants, vals, strict=True):
                        i = v["task"]["id"]
                        assert panels[i]["choices"][len(actual[i])]["edit"] == v["edit"]
                        actual[i].append(val)
            assert actual == table[size]["wins"]
    stats, counts, ranks = [], [], []
    for i in ids:
        base = []
        for s in ("4b", "8b"):
            rows = attempts[s + "-lora", i]
            assert set(rows) == set(range(8))
            base.append(sum(rows.values()))
        assert base == screen[i]["wins"] and min(base) >= 5
        edited = np.array([table[s]["wins"][i] for s in ("4b", "8b")], float) / 8
        assert edited.shape[1] == len(panels[i]["choices"])
        counts.append([*base, edited.shape[1]])
        delta = np.array(base)[:, None] / 8 - edited
        if np.all(np.ptp(edited, axis=1) > 0):
            ranks.append(np.corrcoef(rankdata(edited, axis=1))[0, 1])
        stats.append([np.mean([x, y, x * x, y * y, x * y], axis=1) for x, y in (edited, delta)])
    draws = np.random.default_rng(SEED).integers(len(ids), size=(10000, len(ids)))
    data = np.array(stats)
    x, y, xx, yy, xy = np.concatenate([data.mean(0, keepdims=True), data[draws].mean(1)]).T
    r = (xy - x * y) / np.sqrt((xx - x * x) * (yy - y * y))

    def report(z):
        return dict(point=z[0], ci95=np.quantile(z[1:], [0.025, 0.975]).tolist())

    out = dict(
        parents=len(ids),
        paired_versions=int(np.sum(counts, axis=0)[2]),
        base_rate=(np.mean(counts, axis=0)[:2] / 8).tolist(),
        absolute=report(r[0]),
        delta=report(r[1]),
        difference=report(r[1] - r[0]),
        rank_parents=len(ranks),
        mean_spearman=np.mean(ranks),
        archival_source=digest([table, counts]),
    )
    write(R / "pilot.json", out)
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local", action="store_true")
    pilot(p.parse_args().local)
