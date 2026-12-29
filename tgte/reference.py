"""The only interface to the larger model is a constrained position label."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from tgte.io import batched, load, save
from tgte.rollout import reward, success
from tgte.selection import menu, nominate, position_id, propose

SYSTEM = """You select a starting state for a smaller agent to practise the SAME task under its original step limit.
You will see four complete attempts by that agent. Use only a position label. A label means the state AFTER the labeled action: all actions up to this label will be replayed and the agent will decide the next action. No advice can be sent. Prefer states just BEFORE an important decision, with enough steps remaining, where alternate next actions are likely to lead to different final scores. A recoverable failure is admissible. Avoid terminal or hopeless states. Repeated observations refer to previously printed text by ID. Choose exactly one entry from the final list. Output its label only."""


def render(group):
    initial = group[0]["initial"]["obs"]
    lines = [f"Step limit: {group[0]['task']['limit']}. Initial observation:", initial]
    dictionary = {initial: "initial"}
    for i, t in enumerate(group):
        lines.append(f"Attempt {'ABCD'[i]} (final reward {reward(t):.5g}, success {success(t)}):")
        for d, step in enumerate(t["steps"], 1):
            obs = step["state"]["obs"]
            label = position_id(i, d)
            if obs in dictionary:
                text = "same as " + dictionary[obs]
            else:
                dictionary[obs] = label
                text = obs
            lines.append(f"{label} {step['action']} -> {text}")
    return "\n".join(lines)


def requests_for(group):
    quota = len(propose(group))
    labels = sorted(c["position"] for c in menu(group).values())
    return dict(text=render(group), labels=labels, quota=quota)


def prompts_for(tok, inp, used):
    available = [p for p in inp["labels"] if p not in used]
    instruction = "Choose one position."
    if used:
        instruction = f"Position {used[0]} already selected. Choose a different, complementary position."
    text = inp["text"] + "\n" + instruction + " Options: " + ", ".join(available)
    prompt = tok.apply_chat_template(
        [dict(role="system", content=SYSTEM), dict(role="user", content=text)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return prompt, available


def select(engine, tok, grouped, out, batch_size=6):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    all_rows = {}
    for start, keys in batched(list(grouped), batch_size):
        file = out / f"{start:05}.json.gz"
        if file.exists():
            result = load(file)
            if list(result) != keys:
                raise RuntimeError("Selector shard does not match the initial collection")
        else:
            inputs = {k: requests_for(grouped[k]) for k in keys}
            result = {k: dict(labels=[], calls=[]) for k in keys}
            for slot in range(2):
                todo = [k for k in keys if inputs[k]["quota"] > slot]
                params, prompts = [], []
                if not todo:
                    continue
                for k in todo:
                    prompt, options = prompts_for(tok, inputs[k], result[k]["labels"])
                    prompts.append(prompt)
                    params.append(
                        SamplingParams(
                            temperature=0,
                            max_tokens=8,
                            structured_outputs=StructuredOutputsParams(choice=options),
                        )
                    )
                outputs = engine.generate(prompts, params, use_tqdm=False)
                for k, pred, prompt in zip(todo, outputs, prompts, strict=True):
                    top = pred.outputs[0]
                    pos = top.text.strip()
                    if pos not in inputs[k]["labels"] or pos in result[k]["labels"]:
                        raise RuntimeError(f"Invalid selector output for {k}: {pos!r}")
                    result[k]["labels"].append(pos)
                    result[k]["calls"].append(
                        dict(
                            input_tokens=len(pred.prompt_token_ids),
                            output_tokens=len(top.token_ids),
                            cached=int(getattr(pred, "num_cached_tokens", 0) or 0),
                            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                        )
                    )
            for k, r in result.items():
                nominate(grouped[k], r["labels"])
            save(file, result)
        all_rows.update(result)
        print(f"{out} {len(all_rows)}/{len(grouped)} elapsed={time.monotonic() - t0:.1f}s", flush=True)
    calls = [c for row in all_rows.values() for c in row["calls"]]
    save(
        out / "summary.json",
        dict(
            model="Qwen/Qwen3-32B-AWQ",
            tasks=len(grouped),
            calls=len(calls),
            elapsed=time.monotonic() - t0,
            **{k: sum(c[k] for c in calls) for k in ["input_tokens", "output_tokens", "cached"]},
        ),
    )
    return all_rows


def nominations(path):
    path = Path(path)
    meta = load(path / "summary.json")
    result = {k: r["labels"] for f in sorted(path.glob("*.json.gz")) for k, r in load(f).items()}
    assert len(result) == meta["tasks"]
    return result
