"""Inspect an individual logged interaction. Standard library only, read-only."""

from __future__ import annotations

import argparse
import json

from scripts.evidence import CASES
from tgte.io import load
from tgte.rollout import GROUP, finished, prefix, reward, success, tokens
from tgte.study import RUNS, protocol


def recorded(path, task_id):
    for f in sorted(path.glob("*.json.gz")):
        rows = [t for t in load(f) if t["task"]["id"] == task_id]
        if rows:
            expected = GROUP if path.name == "train" else 1
            if len(rows) != expected or any(t["start"] for t in rows):
                raise ValueError(f"Unexpected episode group in {f}")
            return rows
    raise LookupError(f"未在 {path} 找到题目 {task_id}")


def probes(folder, task_id):
    decision = load(folder / "evidence.json.gz")[task_id]
    chosen = decision["selected"]
    if chosen is None:
        return [], decision
    target = load(folder / "starts.json.gz")["starts"][task_id]
    for f in sorted((folder / "probes").glob("*.json.gz")):
        shard = load(f)
        valid = [item for item in shard["evidence"] if "rejected" not in item]
        if chosen in valid:
            begin = GROUP * valid.index(chosen)
            rows = shard["probes"][begin : begin + GROUP]
            d = chosen["depth"]
            assert all(t["start"] == d and prefix(t, d) == target for t in rows)
            assert [reward(t) for t in rows] == chosen["rewards"]
            assert [t["steps"][d]["action"] for t in rows] == chosen["first_actions"]
            return rows, decision
    raise LookupError(f"未找到 {task_id} 的试做记录")


def visits(path, task_id, iteration=None):
    """Emit complete GRPO groups only, indexed by the logged batch number."""
    for f in sorted((path / "steps").glob("*.json")):
        if iteration is not None and int(f.stem) != iteration:
            continue
        step = load(f)
        for j, entry in enumerate(step["groups"]):
            if entry["key"] != task_id:
                continue
            batch = load(path / "episodes" / (f.stem + ".json.gz"))
            group = [t for t in batch["traces"] if t["task"]["id"] == task_id]
            d = entry["start"]
            assert len(group) == GROUP and all(map(finished, group))
            assert all(t["start"] == d and prefix(t, d) == prefix(group[0], d) for t in group)
            assert [reward(t) for t in group] == entry["rewards"]
            yield dict(
                **entry,
                iteration=step["iteration"],
                final=step["final"],
                token_start=step["token_start"],
                advantages=step["stats"]["advantages"][j * GROUP : (j + 1) * GROUP],
                trajectories=group,
            )


def show(rows, member=None, observations=False):
    if not rows:
        return
    d = rows[0]["start"]
    left = rows[0]["task"]["limit"] - d
    print(f"回放 {d} 步，接手时剩 {left} 次操作。")
    for idx, t in enumerate(rows, 1):
        command = t["steps"][d]["action"]
        label = "成功" if success(t) else "失败"
        print(f"  {idx}  {label}  得分 {reward(t):g}  新生成 {tokens(t)} token  第一条动作 {command!r}")
    if member is None:
        return
    if not 1 <= member <= len(rows):
        raise ValueError(f"轨迹序号应在 1 到 {len(rows)} 之间")
    t = rows[member - 1]
    if observations:
        print(t["initial"]["obs"])
    for i, step in enumerate(t["steps"], 1):
        source = "回放" if i <= d else "生成"
        print(f"  {i:>2}  {source}  {step['action']}")
        if observations:
            print("      " + step["state"]["obs"].replace("\n", "\n      "))


def inspect(args):
    folder = RUNS / args.model / args.env
    source = folder / args.arm
    trained = source / f"seed-{args.seed}"
    task_id = args.task or CASES[args.env]
    phase = args.phase
    if phase == "initial":
        return [{"trajectories": recorded(folder / "train", task_id)}]
    if phase == "probe":
        if args.arm not in ("self", "reference"):
            raise ValueError("只有两种选点方案有候选试做记录")
        trials, decision = probes(source, task_id)
        return [{"trajectories": trials, "decision": decision}]
    if phase == "train":
        if args.arm == "base":
            raise ValueError("原版模型没有训练组")
        if not (trained / "steps").is_dir():
            raise LookupError(f"未找到 {trained} 的训练日志")
        return list(visits(trained, task_id, args.iteration))
    if args.task is None:
        raise ValueError("查看评测需要指定 --task，题号见对应分区的清单")
    return [{"trajectories": recorded((folder if args.arm == "base" else trained) / phase, task_id)}]


def main():
    plan = protocol()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("env", choices=plan["envs"])
    parser.add_argument("phase", choices=["initial", "probe", "train", "test", "extended"])
    parser.add_argument("--model", default="4b", choices=plan["models"])
    parser.add_argument("--arm", default="self", choices=[*plan["arms"], "base", "deferred"])
    parser.add_argument("--seed", type=int, default=plan["seeds"][0], choices=plan["seeds"])
    parser.add_argument("--task", help="Exact ID from the split manifest, default is the report example")
    parser.add_argument("--iteration", type=int, help="0-based training batch number")
    parser.add_argument(
        "--member", type=int, choices=range(1, GROUP + 1), help="1-based trajectory to print"
    )
    parser.add_argument(
        "--observations", action="store_true", help="Print recorded observations for --member"
    )
    parser.add_argument("--json", action="store_true", help="Print raw logged data, including token IDs")
    args = parser.parse_args()
    if args.iteration is not None and args.phase != "train":
        parser.error("--iteration only applies to train")
    if args.phase in ("test", "extended") and args.member not in (None, 1):
        parser.error("Evaluation has just one rollout per task")
    if args.observations and args.member is None:
        parser.error("--observations requires --member")
    try:
        sections = inspect(args)
    except (ValueError, KeyError, LookupError, FileNotFoundError) as err:
        parser.error(str(err))
    if args.json:
        print(json.dumps(sections, ensure_ascii=False))
        return
    print(args.model, args.env, args.task or CASES[args.env], args.phase)
    if not sections:
        print("该范围内没有用于 GRPO 的完整四条轨迹。")
    for section in sections:
        if "decision" in section:
            rec = section["decision"]
            decision = rec["selected"]
            label = decision["position"] if decision else ("暂缓" if rec["deferred"] else "原始")
            print(f"原始四次得分 {rec['initial_rewards']}，采用位置 {label}。")
        if "iteration" in section:
            adv = [round(a, 4) for a in section["advantages"]]
            print(
                f"第 {section['iteration']} 批  已用 {section['token_start']:,} token  "
                f"{section['event']}  深度 {section['start']} → {section['after']}  优势 {adv}"
            )
        show(section["trajectories"], args.member, args.observations)


if __name__ == "__main__":
    main()
