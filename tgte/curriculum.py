"""Per-instance handoff depth and schedule. No stored future enters the policy."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from tgte.rollout import GROUP, finished, origin, prefix, reward, success


@dataclass
class Stage:
    depth: int = 0
    history: list[int] = field(default_factory=list)
    streak_win: int = 0
    streak_flat_fail: int = 0
    revisit_after: int = 0
    visits: int = 0

    def observe(self, rows, final=False):
        if len(rows) != GROUP or not all(finished(t) for t in rows):
            raise ValueError("Expected four completed episodes")
        expected = 0 if final else self.depth
        if not all(
            t["start"] == expected and prefix(t, expected) == prefix(rows[0], expected) for t in rows
        ):
            raise ValueError("Different starts in a GRPO group")
        self.visits += 1
        if final:
            self.depth = self.streak_win = self.streak_flat_fail = 0
            self.history.clear()
            return "final"
        wins = sum(map(success, rows))
        self.streak_win = self.streak_win + 1 if wins == GROUP else 0
        flat_fail = wins == 0 and len(set(map(reward, rows))) == 1
        self.streak_flat_fail = self.streak_flat_fail + 1 if flat_fail else 0
        if self.depth and self.streak_win >= 2:
            self.history.append(self.depth)
            self.depth //= 2
            self.streak_win = self.streak_flat_fail = 0
            return "advance"
        if self.history and self.streak_flat_fail >= 2:
            self.depth = self.history.pop()
            self.streak_win = self.streak_flat_fail = 0
            return "rollback"
        return "continue"


class Schedule:
    """Uniform shuffled passes over available tasks with a one-update delay
    for originally flat failures that have no usable intermediate prefix.
    """

    def __init__(self, tasks, starts, deferred, seed):
        self.items = {t["id"]: t for t in tasks}
        self.starts = starts
        self.state = {
            k: Stage(depth=starts[k]["start"] if k in starts else 0, revisit_after=int(k in deferred))
            for k in self.items
        }
        self.rng = random.Random(seed)
        self.queue = []
        self.final = False

    def take(self, n, updates, final):
        if n > len(self.items):
            raise ValueError("A task can occur at most once per update")
        if final and not self.final:
            self.queue.clear()
            self.final = True
        chosen = []
        while len(chosen) < n:
            if not self.queue:
                eligible = [
                    k
                    for k, s in self.state.items()
                    if not s.revisit_after or updates >= s.revisit_after or final
                ]
                # If every available task is flat, keep collecting new groups.
                self.queue = eligible if len(eligible) >= n else list(self.items)
                self.rng.shuffle(self.queue)
            k = self.queue.pop()
            if k not in chosen:
                chosen.append(k)
        return chosen

    def get_start(self, key):
        d = 0 if self.final else self.state[key].depth
        return prefix(self.starts[key], d) if d else origin(self.items[key])

    def dump(self):
        return dict(
            state={k: asdict(s) for k, s in self.state.items()},
            rng=self.rng.getstate(),
            queue=self.queue,
            final=self.final,
        )

    def restore(self, data):
        self.state = {k: Stage(**s) for k, s in data["state"].items()}
        self.rng.setstate(data["rng"])
        self.queue = data["queue"]
        self.final = data["final"]
