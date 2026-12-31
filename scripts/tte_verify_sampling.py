"""Verify unique sampling seeds, context limits and optional native receipts from both raw archives."""

import argparse
import gzip
import json
from array import array
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np


def derive(values):
    """Use the high 60 bits of the digest independently of the inference implementation."""
    msg = json.dumps(values, ensure_ascii=False, sort_keys=True).encode()
    return int.from_bytes(sha256(msg).digest()[:8], "big") >> 4


def check_block(path, expected, env, alias, stage, episodes, actions, receipt=None):
    cap, steps = (48, 12) if env == "web" else (24, 30)
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected, path
    data = json.loads(gzip.decompress(raw))
    assert (data["env"], data["policy"], data["stage"]) == (env, alias, stage)
    assert data["settings"]["seed_bits"] == 60 and data["settings"]["context"] == 16384
    counts = Counter(blocks=1, episodes=len(data["rows"]))
    longest = 0
    for row in data["rows"]:
        key = ["tte", env, alias, stage, row["task"]["id"], row["edit"], row["repeat"]]
        seed = row["seed"]
        assert seed == derive(key)
        episodes.append(seed)
        assert 1 <= len(row["steps"]) <= steps
        for turn, a in enumerate(row["steps"]):
            inp, out, trunc = a["input_tokens"], a["output_tokens"], a["truncated"]
            assert 0 < inp <= 16384 - cap and 0 <= out <= cap and trunc >= 0
            assert a["seed"] == derive((seed, turn))
            actions.append(a["seed"])
            longest = max(longest, inp)
            counts["actions"] += 1
            counts["input_tokens"] += inp
            counts["output_tokens"] += out
            counts["truncated"] += trunc
            counts["truncated_turns"] += int(trunc > 0)
            counts["output_at_limit"] += int(out == cap)
    if receipt is not None:
        assert json.loads(receipt.read_bytes()) == dict(
            sha256=expected, episodes=counts["episodes"], actions=counts["actions"]
        ), receipt
    return data["gpu"], counts, longest


def verify(root, native):
    panels, logs = root / "results" / "tte", root / "runs" / "tte"
    audit = json.loads((panels / "audit.json").read_bytes())
    episodes, actions = array("Q"), array("Q")
    devices = Counter()
    total = Counter()
    results = {}
    for env in ["web", "alf"]:
        summary = Counter()
        agents = defaultdict(Counter)
        longest = 0
        for stage in ["base", "table", "rebase", "retest"]:
            source = logs / env / stage
            panel = json.loads((panels / f"{env}-{stage}.json").read_bytes())
            assert set(p.relative_to(source).as_posix() for p in source.glob("*/*.json.gz")) == {
                f"{alias}/{p}" for alias, policy in panel["policies"].items() for p in policy["files"]
            }
            counts = Counter()
            for alias, policy in panel["policies"].items():
                for fname, sha in policy["files"].items():
                    path = source / alias / fname
                    receipt = (logs / "audit" / path.relative_to(logs)).with_suffix("") if native else None
                    device, block, high = check_block(
                        path, sha, env, alias, stage, episodes, actions, receipt
                    )
                    devices[device] += block["episodes"]
                    counts.update(block)
                    agents[alias].update(block)
                    longest = max(longest, high)
            for k, v in audit[env]["replays"][stage].items():
                assert counts[k] == v
            print(env, stage, counts["episodes"], counts["actions"], flush=True)
            summary.update(counts)
        total.update(summary)
        results[env] = dict(
            summary, longest_input=longest, output_limit=48 if env == "web" else 24, by_model=dict(agents)
        )
    assert devices == audit["devices"]
    for k in ["episodes", "actions", "input_tokens", "output_tokens", "truncated", "truncated_turns"]:
        assert total[k] == audit["totals"][k]
    ne = np.unique(np.frombuffer(episodes, dtype=np.uint64)).size
    na = np.unique(np.frombuffer(actions, dtype=np.uint64)).size
    assert ne == len(episodes) == audit["unique_seeds"]
    assert na == len(actions) == audit["totals"]["actions"]
    results["total"] = dict(total, unique_episode_seeds=ne, unique_action_seeds=na)
    results["devices"] = dict(sorted(devices.items()))
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain active.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--native", action="store_true", help="Also compare every local replay receipt")
    p.add_argument("--out", type=Path, help="Save a new report instead of checking the published one")
    args = p.parse_args()
    report = verify(args.root, args.native)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    else:
        expected = args.root / "results" / "tte" / "sampling.json"
        if report != json.loads(expected.read_bytes()):
            raise ValueError(f"Sampling totals differ from {expected}")
    print(report["total"])
