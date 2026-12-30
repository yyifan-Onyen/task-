"""Portable analysis inputs, outcomes, diagnostics and resource accounting for the pilot."""

import csv
from collections import Counter

import numpy as np

from tgte.core import N, digest, read, sentence, write
from tgte.lgte_extract import LAYER, atoms, parents
from tgte.lgte_pool import purchase, records, typical
from tgte.lgte_screen import POLICIES, RESULT, RUN, SEED
from tgte.solve import model_info
from tgte.study import key


def export_features(policy, anchors, wins):
    vectors, fields, indices, groups, simple, fingerprints = [], [], [], [], [], []
    cost = Counter()
    witnesses = read(RESULT / "witnesses.json")
    info = model_info(policy)
    for idx, variants in parents().items():
        edits = atoms(variants)
        with np.load(RUN / "extract" / policy / f"{idx}.npz") as f:
            assert f["layer"] == LAYER and f["repeat"] == anchors[idx]["repeat"]
            assert f["adapter"].item() == info["adapter_sha256"]
            assert f["keys"].tolist() == list(edits)
            fingerprints.append(f["source"].item())
            pos = {k: len(vectors) + j for j, k in enumerate(edits)}
            vectors.extend(f["directions"])
            fields.extend(e["field"] for e in edits.values())
            cost["seconds"] += float(f["seconds"])
            cost["input_tokens"] += int(f["tokens"].sum())
            cost["prompts"] += len(f["tokens"])
        for v, w in zip(variants, witnesses[idx], strict=True):
            assert v["edit"] == w["edit"]
            simple.append(w["simple"])
            groups.append(idx)
            row = [pos[digest(e)] for e in v["edit"]]
            indices.append(row + [-1] * (2 - len(row)))
    np.savez_compressed(
        RESULT / f"features-{policy}.npz",
        directions=np.stack(vectors),
        fields=fields,
        indices=indices,
        groups=groups,
        simple=simple,
        y=np.array(wins) / N,
        input_digests=fingerprints,
    )
    return cost


def classify(row, old):
    end = row["frames"][-1]
    if row["ok"]:
        return "success"
    if not end["done"]:
        return "timeout"
    if end["asin"] == old["asin"]:
        return "same_asin"
    return "other_asin"


def spread(wins):
    a = np.array(wins)
    hist = np.bincount(a, minlength=N + 1)
    return dict(
        n=len(a),
        rate=float(a.mean() / N),
        hist=hist.tolist(),
        zero=int(hist[0]),
        partial=int(hist[1:-1].sum()),
        all=int(hist[-1]),
        middle=int(hist[2:7].sum()),
        mean_absolute_gap=float(np.abs(a / N - 0.5).mean()),
    )


def paired_interval(diff):
    rng = np.random.default_rng(SEED)
    values = np.asarray(diff)
    samples = rng.choice(values, size=(10000, len(values))).mean(axis=1)
    return dict(mean=float(values.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist())


def write_csv(name, rows):
    with (RESULT / name).open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def episode(policy, row, stage, variant, label):
    end = row["frames"][-1]
    purchase_info = purchase(end)
    return dict(
        policy=policy,
        stage=stage,
        task=row["task"]["id"],
        variant=variant,
        repeat=row["repeat"],
        seed=row["seed"],
        steps=len(row["steps"]),
        outcome=label,
        ok=int(row["ok"]),
        native=row["native"],
        asin=end["asin"] if end["done"] else "",
        cents=purchase_info["cents"] if purchase_info else "",
        options=str(end["options"]) if end["done"] else "",
        input_tokens=sum(s["input_tokens"] for s in row["steps"]),
        output_tokens=sum(s["output_tokens"] for s in row["steps"]),
    )


def one_policy(p, selection, episodes):
    originals, screen_cost = records("screen", p)
    assert screen_cost == selection["cost"][p]
    for rr in originals.values():
        for r in rr:
            episodes.append(episode(p, r, "screen", 0, "success" if r["ok"] else "failure"))
    anchors = {idx: typical(originals[idx, digest(None)]) for idx in selection["pilot"]}
    data, cost = records("pilot", p)
    results, labels, exact, orig, by_field = [], Counter(), 0, [], {}
    for idx, variants in parents().items():
        old = anchors[idx]["frames"][-1]
        orig.append(sum(r["ok"] for r in originals[idx, digest(None)]))
        assert old["asin"] == selection["screen"][idx]["asins"][POLICIES.index(p)]
        for j, v in enumerate(variants, 1):
            rr = data[key(v)]
            successes = sum(r["ok"] for r in rr)
            results.append(successes)
            if len(v["edit"]) == 1:
                by_field.setdefault(v["edit"][0]["field"], []).append(successes)
            for r in rr:
                label = classify(r, old)
                labels[label] += 1
                if label == "same_asin" and old["options"] == r["frames"][-1]["options"]:
                    exact += 1
                episodes.append(episode(p, r, "pilot", j, label))
    a = np.array(results).reshape(-1, 4)
    extract = export_features(p, anchors, results)
    info = model_info(p)
    return np.array(results), dict(
        model={k: v for k, v in info.items() if k not in ("path", "adapter")},
        screening=spread(orig),
        pilot=spread(results),
        single=spread(a[:, :2].ravel()),
        pair=spread(a[:, 2:].ravel()),
        pair_minus_single=paired_interval((a[:, 2:].mean(1) - a[:, :2].mean(1)) / N),
        single_by_field={k: spread(v) for k, v in by_field.items()},
        outcomes=labels,
        exact_same_failed_order=exact,
        cost=dict(screen=screen_cost, pilot=cost, extract=extract),
    )


def main():
    selection = read(RESULT / "selection.json")
    assert selection["pilot"] == list(parents())
    assert len(set(selection["reserve"]) & set(parents())) == 0
    episodes, report, wins = [], {}, []
    for p in POLICIES:
        y, report[p] = one_policy(p, selection, episodes)
        wins.append(y)
    candidates = []
    menu_total = 0
    for i, (idx, group) in enumerate(parents().items()):
        menu_total += sum(selection["screen"][idx]["counts"].values())
        for j, v in enumerate(group):
            a, b = [int(x[4 * i + j]) for x in wins]
            candidates.append(
                dict(
                    task=idx,
                    variant=j + 1,
                    requirements=len(v["edit"]),
                    wins_4b=a,
                    wins_8b=b,
                    both_zero=int(a == b == 0),
                    original=v["task"]["original"],
                    edit=sentence(v["edit"]),
                )
            )
    zeros = [r for r in candidates if r["both_zero"]]
    report["joint"] = dict(
        both_zero=len(zeros),
        zero_parents=len({r["task"] for r in zeros}),
        zero_singles=sum(r["requirements"] == 1 for r in zeros),
        all_four_double_zero=int(np.sum((wins[0] + wins[1]).reshape(-1, 4).sum(1) == 0)),
        same_item_anchors=sum(len(set(selection["screen"][idx]["asins"])) == 1 for idx in parents()),
        cross_policy_pearson=float(np.corrcoef(*wins)[0, 1]),
    )
    report["pool"] = dict(
        screened=len(selection["screen"]),
        common_pass=sum("repeats" in s for s in selection["screen"].values()),
        pilot=len(selection["pilot"]),
        reserve=len(selection["reserve"]),
    )
    totals = Counter()
    for p in POLICIES:
        for cost in report[p]["cost"].values():
            totals.update(cost)
    report["cost"] = dict(
        total=totals,
        gpu_hours=totals["seconds"] / 3600,
        catalog_feasible=menu_total,
        exhaustive_episodes_before_replay=menu_total * N * 2,
        per_variant={k: v / 480 for k, v in totals.items()},
    )
    assert len(episodes) == 13088 and len(candidates) == 480
    write_csv("episodes.csv", episodes)
    write_csv("labels.csv", candidates)
    if zeros:
        write_csv("both-zero.csv", zeros)
    write(RESULT / "pilot-summary.json", report)


if __name__ == "__main__":
    main()
