"""ALFWorld transfer diagnostic. Use the simulator's success flag and preserve the original room."""

import hashlib
import os
import random
from functools import lru_cache
from pathlib import Path

ALF_ROOT = Path(os.environ.get("ALFWORLD_DATA", Path.home() / ".cache/alfworld")) / "json_2.1.1"


class Household:
    @staticmethod
    def setup():
        import fast_downward
        import textworld
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
        from textworld.envs.pddl import logic

        fast_downward.pddl2sas = lru_cache(32)(fast_downward.pddl2sas)
        logic.GameLogic = lru_cache(32)(logic.GameLogic)
        return textworld, AlfredDemangler

    def __init__(self, slot, shared):
        self.shared = shared
        self.game = None
        self.key = None

    def reset(self, task, edit, seed):
        assert edit is None and task["id"].startswith("valid_unseen/")
        textworld, demangler = self.shared
        random.seed(task["seed"])
        path = str(ALF_ROOT / task["id"])
        if self.game is None:
            self.game = textworld.start(
                path,
                request_infos=textworld.EnvInfos(won=True, moves=True),
                wrappers=[demangler(shuffle=False)],
            )
        elif self.key != path:
            self.game.load(path)
        self.key = path
        return self.state(self.game.reset())

    def state(self, s):
        facts = "\n".join(sorted(map(str, s["_facts"])))
        return dict(
            obs=s.feedback.strip(),
            won=bool(s["won"]),
            done=bool(s.get("done") or s["won"]),
            moves=int(s.moves),
            state_sha256=hashlib.sha256(facts.encode()).hexdigest(),
        )

    def step(self, action):
        return self.state(self.game.step(action)[0])
