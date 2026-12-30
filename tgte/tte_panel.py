"""Public response data, group folds and target calibration prefixes. No simulator required."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from scripts.tte_models import MODELS
from tgte.core import N, digest, read, write
from tgte.lete_house import unpack_edit
from tgte.tte_house import OUTPUT
from tgte.tte_pool import SEED, R, load_gzip, save_gzip

BUDGETS = (0, 8, 16, 32, 64)
PARTS = {"web": (200, 20), "alf": (100, 10)}
ALIASES = list(MODELS)
SPLITS = ("agent", "family")
PRIORITY = ("q8", "g12", "l8", "q4", "g4", "l3")


def floor(i):
    return i.split("/")[1].split("-")[-1]


def group_homes(menus):
    groups = defaultdict(list)
    for i in menus:
        groups[floor(i)].append(i)
    order = sorted(groups, key=lambda g: (-len(groups[g]), digest(["room", g])))
    buckets = [[] for _ in range(5)]
    for g in order:
        min(buckets, key=len).extend(groups[g])
    assert min(map(len, buckets)) >= 20, list(map(len, buckets))
    return [sorted(b, key=lambda i: digest([SEED, "select", i]))[:20] for b in buckets]


def assemble(env):
    if env == "alf":
        all_menus = {}
        index = {}
        for file in sorted(OUTPUT.glob("tasks-*.json")):
            for task in read(file):
                assert index.setdefault(task["id"], task) == task
        tasks = list(index.values())
        assert len(tasks) == 346, "Finish checking the ALFWorld candidate pool first"
        for t in tasks:
            m = read(OUTPUT / (digest(t["id"])[:16] + ".json"))
            if m:
                assert m["task"]["id"] == t["id"]
                all_menus[t["id"]] = m
        groups = group_homes(all_menus)
        menus = {i: all_menus[i] for group in groups for i in group}
        save_gzip(R / "alf-menus.json.gz", menus)
        print(len(all_menus), "verified", len(tasks), "tested")
        print(Counter(unpack_edit(i, [])[0] for i in menus))
        print(Counter(floor(i) for i in menus))
    else:
        menus = load_gzip(R / "web-menus.json.gz")
        ids = sorted(menus, key=lambda i: digest([SEED, "fold", i]))
        groups = [ids[j::5] for j in range(5)]
    spec = dict(groups=groups, menus=digest(menus))
    file = R / f"{env}-split.json"
    if file.exists():
        assert read(file) == spec
    validate(env, spec, menus)
    write(file, spec)


def validate(env, spec, menus):
    size, width = PARTS[env]
    groups = spec["groups"]
    assert spec["menus"] == digest(menus)
    assert len(groups) == 5 and all(len(g) == size // 5 for g in groups)
    assert set(sum(groups, [])) == set(menus) and len(menus) == size
    if env == "alf":
        assert sum(len(set(map(floor, g))) for g in groups) == len(set(map(floor, menus)))
    for i, m in menus.items():
        assert m["task"]["id"] == i and len(m["choices"]) == width
        assert len({digest(c["edit"]) for c in m["choices"]}) == width
        if env == "alf":
            assert len({c["instruction"] for c in m["choices"]}) == width
        assert all(1 <= len(c["actions"]) <= (12 if env == "web" else 30) for c in m["choices"])


def sources(target, split):
    assert split in SPLITS and target in ALIASES
    return [s for s in PRIORITY if (s != target if split == "agent" else s[0] != target[0])]


def ties(env, i, width):
    return np.argsort([digest(["tie", env, i, j]) for j in range(width)])


@dataclass
class Panel:
    env: str
    groups: list
    menus: dict
    ids: list

    @classmethod
    def open(cls, env):
        menus = load_gzip(R / f"{env}-menus.json.gz")
        spec = read(R / f"{env}-split.json")
        validate(env, spec, menus)
        return cls(env, spec["groups"], menus, sum(spec["groups"], []))

    @property
    def width(self):
        return PARTS[self.env][1]

    def trials(self, stage):
        src = read(R / f"{self.env}-{stage}.json")
        assert src["menus"] == digest(self.menus) and digest(src["models"]) == digest(MODELS)
        width = 1 if stage in ("base", "rebase") else self.width
        mats = []
        for alias in ALIASES:
            item = src["policies"][alias]
            masks = item["masks"]
            assert set(masks) == set(self.ids)
            x = np.array([masks[i] for i in self.ids])
            assert x.shape == (len(masks), width) and x.min() >= 0 and x.max() < 2**N
            result = (x[..., None] >> np.arange(N)) & 1
            assert result.size == item["cost"]["episodes"] and result.sum() == item["cost"]["wins"]
            mats.append(result)
        return np.array(mats)

    def partition(self, fold):
        idx = np.arange(len(self.ids)).reshape(5, -1)
        test = idx[fold]
        cal = idx[(fold + 1) % 5]
        train = np.concatenate([idx[(fold + k) % 5] for k in (2, 3, 4)])
        return train, cal, test

    def calibration(self, fold, seed=SEED):
        _, cal, _ = self.partition(fold)
        order = sorted(cal.tolist(), key=lambda k: digest([seed, self.env, fold, self.ids[k]]))
        candidates = {
            k: sorted(range(self.width), key=lambda j: digest([seed, "pair", self.ids[k], j]))
            for k in order
        }
        pairs = [(k, candidates[k][j]) for j in range(self.width) for k in order]
        return np.array(pairs[: max(BUDGETS)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=PARTS)
    assemble(p.parse_args().env)
