"""Measure BF16 numerical differences at real agent decisions.

Feed the exact same tokens to both paths. The HF model processes whole histories
using causal attention. The paged path receives the sequence one interaction at
a time and is forced to advance using the original logged IDs. No update occurs.
"""

from __future__ import annotations

import argparse
import gc
import math
from collections import Counter

import torch

from tgte.identity import object_hash, saved_adapter, state_digest
from tgte.io import load, save
from tgte.policy import Decoder, load_policy
from tgte.rollout import GROUP, MAX_ACTION, TEMPERATURE, Chat, finished, prefix, tokens
from tgte.study import RUNS, protocol


def rows_for(size, env, n):
    folder = RUNS / size / env
    raw = []
    for f in sorted((folder / "train").glob("*.json.gz")):
        raw.extend(load(f)[::4])
        if len(raw) >= n:
            break
    continuation = []
    selected = load(folder / "self/starts.json.gz")["starts"]
    for f in sorted((folder / "self/probes").glob("*.json.gz")):
        batch = load(f)
        for t in batch["probes"][::4]:
            if selected.get(t["task"]["id"]) == prefix(t, t["start"]):
                continuation.append(t)
                if len(continuation) >= n:
                    return raw[:n] + continuation
    raise RuntimeError("Too few selected prefixes for this check")


def online_rows(size, env, seed, n):
    """First member of the first n *complete* groups in each condition.

    Draw one example per distinct training task within each condition. This
    ordering is independent of rewards, gradients and held-out comparisons.
    """
    path = RUNS / size / env / "self" / f"seed-{seed}"
    buckets = {"curriculum_handoff": {}, "final_origin": {}}
    for file in sorted((path / "steps").glob("*.json")):
        step = load(file)
        key = "final_origin" if step["final"] else "curriculum_handoff"
        found = buckets[key]
        if len(found) >= n:
            continue
        if not any((g["start"] == 0) == step["final"] for g in step["groups"]):
            continue
        batch = load(path / "episodes" / (file.stem + ".json.gz"))
        for i in range(0, len(batch["traces"]), GROUP):
            rows = batch["traces"][i : i + GROUP]
            row = rows[0]
            if (row["start"] == 0) != step["final"] or not all(map(finished, rows)):
                continue
            found.setdefault(row["task"]["id"], row)
            if len(found) == n:
                break
        if all(len(v) == n for v in buckets.values()):
            return [r for v in buckets.values() for r in v.values()]
    raise RuntimeError(f"Too few online trajectories in {path}")


@torch.no_grad()
def capture(model, tokenizer, batch, digest):
    """Capture with a zero LoRA effect, then restore trained tensors in place.

    A graph holding a stale copy of the trainable projections would be scoring
    the base model here. Check the trained parameters before comparing logits.
    """
    snapshots = []
    if digest is not None:
        from peft import get_peft_model_state_dict

        assert state_digest(get_peft_model_state_dict(model)) == digest
        for name, param in model.named_parameters():
            if ".lora_B." in name:
                snapshots.append((param, param.clone()))
                param.zero_()
        assert snapshots and state_digest(get_peft_model_state_dict(model)) != digest
    dec = Decoder(model, tokenizer, batch=batch, pages=320)
    if digest is not None:
        for param, trained in snapshots:
            param.copy_(trained)
        assert state_digest(get_peft_model_state_dict(model)) == digest
    return dec


@torch.inference_mode()
def dense(model, chat, rows):
    """Keep predictions just before action tokens. Env tokens remain inputs."""
    result = []
    for trace in rows:
        prompt, completion, mask = chat.train(trace)
        positions = [i + len(prompt) - 1 for i, yes in enumerate(mask) if yes]
        ids = torch.tensor([prompt + completion], device="cuda")
        which = torch.tensor(positions, device="cuda")
        logits = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=which
        ).logits[0]
        assert len(logits) == tokens(trace)
        result.append(logits.contiguous())
    return result


@torch.inference_mode()
def streamed(decoder, chat, rows):
    env = rows[0]["task"]["env"]
    slots = list(range(len(rows)))
    decoder.reset()
    pieces = {i: chat.live(prefix(row, row["start"])) for i, row in enumerate(rows)}
    all_commands = {i: [s["ids"] for s in row["steps"][row["start"] :]] for i, row in enumerate(rows)}
    turn = 0
    captured = [[] for _ in rows]
    try:
        while slots:
            ids = {i: all_commands[i][turn] for i in slots}

            def force(logits, temperature, generator):
                step = force.step
                force.step += 1
                issued = [0] * len(logits)
                for j, i in enumerate(slots):
                    if step < len(ids[i]):
                        offset = j if step == 0 else i
                        issued[offset] = ids[i][step]
                        captured[i].append(logits[offset].clone())
                return torch.tensor(issued, dtype=torch.long, device=logits.device)

            force.step = 0
            decoder._sample = force
            result = decoder.act(slots, [pieces[i] for i in slots], TEMPERATURE, MAX_ACTION[env], None)
            assert result == ids
            turn += 1
            slots = [i for i in slots if turn < len(all_commands[i])]
            pieces = {i: result[i][-1:] + chat.after(rows[i], rows[i]["start"] + turn) for i in slots}
    finally:
        del decoder._sample
    return [torch.stack(r) for r in captured]


@torch.inference_mode()
def compare(ref, paged, ids):
    assert ref.shape == paged.shape and len(ref) == len(ids)
    stats = []
    for start in range(0, len(ids), 72):
        r = ref[start : start + 72].float()
        p = paged[start : start + 72].float()
        labels = torch.tensor(ids[start : start + 72], device=r.device)[:, None]
        raw = (p - r).abs()
        rs = (r / TEMPERATURE).log_softmax(-1)
        ps = (p / TEMPERATURE).log_softmax(-1)
        chosen = (rs.gather(1, labels) - ps.gather(1, labels)).abs().flatten()
        kl = (rs.exp() * (rs - ps)).sum(-1)
        different = r.argmax(-1) != p.argmax(-1)
        top_two = r.topk(2).values
        gap = top_two[:, 0] - top_two[:, 1]
        stats.append(
            torch.stack([raw.mean(-1), raw.amax(-1), chosen, kl, different.float(), gap], dim=1).cpu()
        )
    return torch.cat(stats)


def measure(v):
    assert torch.isfinite(v).all() and len(v) > 0
    disagreement = v[:, 4].bool()
    return dict(
        tokens=len(v),
        top1_different=int(disagreement.sum()),
        top1_agreement=1 - float(disagreement.double().mean()),
        mean_absolute_logit_gap=float(v[:, 0].mean()),
        max_logit_gap=float(v[:, 1].max()),
        chosen_logp_mae=float(v[:, 2].mean()),
        chosen_logp_p99=float(v[:, 2].quantile(0.99)),
        mean_kl_nats=float(v[:, 3].mean()),
        max_kl_nats=float(v[:, 3].max()),
        max_changed_reference_margin=float(v[disagreement, 5].max()) if disagreement.any() else 0.0,
    )


def test(size, env, arm, seed, n):
    parent = RUNS / size / env / arm / f"seed-{seed}"
    adapter = parent / "adapter" if arm != "base" else None
    digest = None
    if adapter:
        digest = saved_adapter(adapter)
        assert load(parent / "complete.json")["final_adapter"] == digest
    prep = rows_for(size, env, n)
    online = online_rows(size, env, seed, n)
    inputs = {
        "initial_origin": prep[:n],
        "selected_probe": prep[n:],
        "curriculum_handoff": online[:n],
        "final_origin": online[n:],
    }
    assert all(len(rows) == n for rows in inputs.values())
    model, tok = load_policy(size, adapter=adapter)
    model.eval()
    chat = Chat(tok)
    dec = capture(model, tok, protocol()["envs"][env]["batch"], digest)
    # Use the same native Qwen3 module on both paths, including any trained LoRA.
    values = []
    choices = []
    samples = {}
    for label, rows in inputs.items():
        ref = dense(model, chat, rows)
        paged = streamed(dec, chat, rows)
        for r, p, t in zip(ref, paged, rows, strict=True):
            commands = [step["ids"] for step in t["steps"][t["start"] :]]
            ids = sum(commands, [])
            x = compare(r, p, ids)
            values.append(x)
            pos = 0
            for c in commands:
                choices.append(x[pos])
                pos += len(c)
        del ref, paged, r, p
        samples[label] = dict(rows=n, traces_sha256=object_hash(rows), **measure(torch.cat(values[-n:])))
    result = dict(
        model=size,
        env=env,
        arm=arm,
        seed=seed if adapter else None,
        adapter=digest,
        input_rows=len(values),
        continued=2 * n,
        samples=samples,
        graph_captured_before_lora_restore=bool(adapter),
        actions=len(choices),
        all_tokens=measure(torch.cat(values)),
        first_tokens=measure(torch.stack(choices)),
    )
    print(result, flush=True)
    save(RUNS / "checks/logits" / f"{size}-{env}-{arm}.json", result)
    chat.encode.cache_clear()
    return result


def summarize(results):
    count = Counter()
    samples = {}
    for r in results:
        m = r["all_tokens"]
        key = r["model"], r["env"]
        digests = {k: v["traces_sha256"] for k, v in r["samples"].items()}
        assert samples.setdefault(key, digests) == digests
        assert sum(v["tokens"] for v in r["samples"].values()) == m["tokens"]
        count.update(
            tokens=m["tokens"],
            changed=m["top1_different"],
            weighted_kl=m["mean_kl_nats"] * m["tokens"],
            actions=r["actions"],
            first_changed=r["first_tokens"]["top1_different"],
            rows=r["input_rows"],
        )
    assert count["tokens"] and math.isfinite(count["weighted_kl"])
    return dict(
        rows=count["rows"],
        actions=count["actions"],
        first_token_different=count["first_changed"],
        tokens=count["tokens"],
        top1_different=count["changed"],
        top1_agreement=1 - count["changed"] / count["tokens"],
        mean_kl_nats=count["weighted_kl"] / count["tokens"],
        details=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["4b", "8b"])
    parser.add_argument("--arm", choices=["base", "self"])
    parser.add_argument("--take", type=int, default=6)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    plan = protocol()
    if args.summarize:
        records = [
            load(RUNS / "checks/logits" / f"{m}-{e}-{a}.json")
            for m in plan["models"]
            for e in plan["envs"]
            for a in ["base", "self"]
        ]
        summary = summarize(records)
        save("results/decoder_check.json", summary)
        print({k: v for k, v in summary.items() if k != "details"})
    else:
        if not args.size or not args.arm:
            parser.error("Choose model size and arm")
        for environment in plan["envs"]:
            test(args.size, environment, args.arm, plan["seeds"][0], args.take)
            gc.collect()
            torch.cuda.empty_cache()
