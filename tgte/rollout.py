"""Generate full episodes and provide replay-checked, loss-masked TRL inputs."""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

from tgte.envs import EnvPool

GROUP = 4
TEMPERATURE = 0.90
MAX_ACTION = {"alfworld": 24, "sciworld": 32, "webshop": 48}
INSTRUCTIONS = {
    "alfworld": (
        "You control a text game. Complete the household task in the room. Reply with exactly one valid command, "
        "without a prefix or explanation. Use the exact numbered names from the observations. "
        "Command syntax: go to PLACE, open PLACE, close PLACE, take OBJECT from PLACE, put OBJECT in/on PLACE, "
        "clean OBJECT with PLACE, heat OBJECT with PLACE, cool OBJECT with PLACE, use OBJECT, "
        'examine OBJECT, inventory, look. Write "in/on" literally. You can carry one item at a time. '
        "Walk to a place before interacting there. A closed container must be opened to look inside. "
        "If a command has no effect, try something different. Keep track of what you already checked."
    ),
    "sciworld": (
        "Complete the task in the interactive ScienceWorld simulation. Respond with exactly one action per turn, "
        "without explanation. Use names from the observations. Available syntax: look around, look at OBJ, "
        "look in OBJ, inventory, open OBJ, close OBJ, go to ROOM, pick up OBJ, put down OBJ, "
        "move OBJ to OBJ, focus on OBJ, activate OBJ, deactivate OBJ, connect OBJ to OBJ, disconnect OBJ, "
        "pour OBJ in OBJ, dunk OBJ in OBJ, mix OBJ, read OBJ, use OBJ on OBJ, flush OBJ, eat OBJ, wait. "
        'Open a closed door with "open door to ROOM". If the simulator asks which object you mean, reply with '
        "the number. Avoid repeating ineffective actions."
    ),
    "webshop": (
        "Buy a product matching the shopping instruction in this simulated store. Reply with exactly one action "
        "and no other text. Start by typing search[keywords] with a concise query. The Search field accepts text, "
        "so click[Search] has no effect. Use click[button text] on subsequent pages. Copy the code of a product link to "
        "open it. Buttons and options are marked on each page. Choose requested options by clicking their values. "
        "click[Buy Now] submits the current purchase and ends the session. Finish within the action limit."
    ),
}


def endpoint(tr):
    return tr["steps"][-1]["state"] if tr["steps"] else tr["initial"]


def success(tr):
    return endpoint(tr)["success"]


def reward(tr):
    return endpoint(tr)["reward"]


def tokens(tr):
    return sum(len(x["ids"]) for x in tr["steps"][tr["start"] :]) + len(tr.get("partial", []))


def finished(tr):
    return endpoint(tr)["done"] or len(tr["steps"]) >= tr["task"]["limit"]


def prefix(tr, depth):
    if not 0 <= depth <= len(tr["steps"]):
        raise ValueError(f"Prefix outside history: {depth}")
    return dict(task=tr["task"], initial=tr["initial"], steps=tr["steps"][:depth], start=depth)


def origin(task):
    return dict(task=task, initial=None, steps=[], start=0)


def replay_matches(tr, frames):
    return [tr["initial"], *[x["state"] for x in tr["steps"]]] == frames


def restore_request(slot, tr):
    return (slot, tr["task"], [x["action"] for x in tr["steps"]])


def action_text(text):
    """Only parse a single command. Invalid commands consume a real turn."""
    lines = text.strip().splitlines()
    return (
        re.sub(r"^(?:Action\s*:|>)\s*", "", lines[0].strip(), flags=re.I).strip().strip('"`').lower()
        if lines
        else ""
    )


class Chat:
    """The same encoder is used for starting, continuing and training.

    Only observations, the fixed task limit and visible actions enter the
    conversation. Trajectory provenance, future actions, scores, state
    fingerprints and the hand-off marker are never encoded.
    """

    def __init__(self, tok):
        self.tok = tok

    @lru_cache(maxsize=16384)
    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def observation(self, tr, index):
        obs = tr["initial"]["obs"] if index == 0 else tr["steps"][index - 1]["state"]["obs"]
        # A lossless reference to a previously shown identical long page.
        if len(obs) > 400 and index:
            previous = [tr["initial"]["obs"]] + [x["state"]["obs"] for x in tr["steps"][: index - 1]]
            if obs in previous:
                obs = f"Exactly the same observation as at step {previous.index(obs)}."
        obs = re.sub(r"[ \t]+", " ", obs)
        if tr["task"]["env"] == "webshop":
            obs = obs.replace("[button] Search [button_]", "Search field: search[keywords]")
        if tr["task"]["env"] == "sciworld" and index:
            obs += "\n" + tr["initial"]["obs"].splitlines()[0]
        left = tr["task"]["limit"] - index
        return f"Step {index} ({left} actions left)\n{obs}"

    def initial(self, tr):
        return self.encode(
            "<|im_start|>system\n"
            + INSTRUCTIONS[tr["task"]["env"]]
            + "<|im_end|>\n<|im_start|>user\n"
            + self.observation(tr, 0)
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ).copy()

    def after(self, tr, index):
        prior = tr["steps"][index - 1]["ids"]
        eos = [] if prior[-1] == self.tok.eos_token_id else [self.tok.eos_token_id]
        return eos + self.encode(
            "\n<|im_start|>user\n"
            + self.observation(tr, index)
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def live(self, tr):
        ids = self.initial(tr)
        for i, step in enumerate(tr["steps"], 1):
            ids.extend(step["ids"])
            ids.extend(self.after(tr, i))
        return ids

    def train(self, tr):
        start = tr["start"]
        assert finished(tr) and start < len(tr["steps"])
        prompt = self.live(prefix(tr, start))
        completion, mask = [], []
        for i, step in enumerate(tr["steps"][start:], start + 1):
            completion.extend(step["ids"])
            mask.extend([1] * len(step["ids"]))
            if i < len(tr["steps"]):
                external = self.after(tr, i)
                completion.extend(external)
                mask.extend([0] * len(external))
        assert sum(mask) == tokens(tr)
        return prompt, completion, mask


class ReplayError(RuntimeError):
    def __init__(self, slot, t):
        super().__init__(f"Unverified replay for {t['task']['id']} at {len(t['steps'])}")
        self.slot = slot


class Runner:
    def __init__(self, decoder, env: EnvPool):
        self.decoder, self.env = decoder, env
        self.chat = Chat(decoder.tok)
        self.counts = defaultdict(int)

    def validate(self, candidates):
        """For known solutions continue the replay to the original success."""
        checks = []
        for k, c in enumerate(candidates):
            tr = c["source"]
            check = tr if success(tr) else prefix(tr, c["depth"])
            checks.append(restore_request(k, check))
        if not checks:
            return []
        states = self.env.send(checks)
        valid = []
        for k, c in enumerate(candidates):
            tr, d = c["source"], c["depth"]
            f = states[k]
            self.counts["validation_resets"] += 1
            self.counts["validation_actions"] += len(f) - 1
            if (
                0 < d < tr["task"]["limit"]
                and d < len(f)
                and not f[d]["done"]
                and replay_matches(prefix(tr, d), f[: d + 1])
                and (not success(tr) or (f[-1]["success"] and replay_matches(tr, f)))
            ):
                valid.append(c)
            else:
                self.counts["invalid_candidates"] += 1
        return valid

    def play(self, starts, seed, temperature=TEMPERATURE, token_cap=None):
        """Batched interactions. Start data contains no future suffixes."""
        import torch

        if not starts:
            return []
        decoder = self.decoder
        if len(starts) > decoder.batch:
            raise ValueError("Too many slots for decoder")
        if any(t["start"] != len(t["steps"]) or len(t["steps"]) >= t["task"]["limit"] for t in starts):
            raise ValueError("Start must contain exactly a non-exhausted prefix")
        trials = [dict(t, steps=t["steps"].copy()) for t in starts]
        states = self.env.send([restore_request(i, t) for i, t in enumerate(trials)])
        # The entire reset request has already run, even if an early slot
        # fails validation. Charge every executed action, including retries.
        self.counts["resets"] += len(states)
        self.counts["replay_actions"] += sum(len(f) - 1 for f in states.values())
        for i, t in enumerate(trials):
            if t["initial"] is None:
                t["initial"] = states[i][0]
            if not replay_matches(t, states[i]) or finished(t):
                self.counts["unstable_restores"] += 1
                raise ReplayError(i, t)
        # Fail closed if resetting the same instance gave different observations.
        same = {}
        for t in trials:
            key = t["task"]["id"], tuple(s["action"] for s in t["steps"])
            if same.setdefault(key, t) != t:
                raise RuntimeError(f"Non-identical same-start group {key}")
        generator = torch.Generator(device=decoder.device).manual_seed(seed)
        remaining = [token_cap]
        self._continue(trials, list(range(len(trials))), generator, temperature, remaining)
        generated = sum(map(tokens, trials))
        assert token_cap is None or token_cap - remaining[0] == generated
        self.counts["generated"] += generated
        return trials

    def _continue(self, trials, slots, generator, temperature, remaining):
        from tgte.policy import CacheCapacity

        d = self.decoder
        d.reset()
        initial_width = len(slots)
        pieces = {i: self.chat.live(trials[i]) for i in slots}
        limit = MAX_ACTION[self.env.env]
        while slots and remaining[0] != 0:
            try:
                output = d.act(
                    slots, [pieces[i] for i in slots], temperature, limit, generator, remaining[0]
                )
            except CacheCapacity:
                # The engine checks capacity before sampling any tokens.
                # Preserve native environments and rebuild only their KV state.
                if len(slots) == 1:
                    if initial_width == 1:
                        raise  # Even a fresh cache cannot hold this one history.
                    # The other rows have ended but still own pages. Refill
                    # only the last live row, preserving its RNG and environment.
                    self.counts["last_slot_rebuilds"] += 1
                    return self._continue(trials, slots, generator, temperature, remaining)
                self.counts["batch_splits"] += 1
                cut = len(slots) // 2
                self._continue(trials, slots[:cut], generator, temperature, remaining)
                self._continue(trials, slots[cut:], generator, temperature, remaining)
                return
            commands = []
            for i, ids in output.items():
                if remaining[0] is not None:
                    remaining[0] -= len(ids)
                if not ids or (ids[-1] not in d.eos and len(ids) < limit):
                    trials[i]["partial"] = ids
                    continue
                text = d.tok.decode(ids, skip_special_tokens=True)
                commands.append((i, None, [action_text(text)]))
            states = self.env.send(commands) if commands else {}
            slots = []
            for i, _, [action] in commands:
                row = trials[i]
                row["steps"].append(dict(action=action, ids=output[i], state=states[i][0]))
                self.counts["new_actions"] += 1
                if not finished(row):
                    # Only the last sampled token remains outside the KV cache.
                    pieces[i] = output[i][-1:] + self.chat.after(row, len(row["steps"]))
                    slots.append(i)
