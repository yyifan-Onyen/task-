"""Small JSON-lines subprocess for each native simulator.

This module also runs on the simulator interpreters (Python 3.8/3.9).
No expert policy, walkthrough or intermediate reward enters a player prompt.
"""

import contextlib
import functools
import hashlib
import json
import os
import random
import sys
import traceback

from tgte.splits import ALF_ROOT, ROOT


def frame(obs, reward=0, done=False, progress=None):
    return dict(
        obs=obs.strip(),
        reward=float(reward),
        done=bool(done),
        success=bool(done and reward == 1),
        progress=progress,
    )


class AlfWorld:
    def __init__(self, slot, shared):
        self.game = None
        self.key = None

    @staticmethod
    def setup():
        from tgte.alf_cache import cache_command_rendering, install

        install()
        if os.environ.get("ALF_RENDER_CACHE", "1") == "1":
            cache_command_rendering()
        import textworld  # noqa: F401 - initialize the worker before threaded requests
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler  # noqa: F401 - initialize the worker before threaded requests

    def reset(self, task):
        import textworld
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

        random.seed(task["seed"])
        path = str(ALF_ROOT / task["id"])
        if self.game is None:
            self.game = textworld.start(
                path,
                request_infos=textworld.EnvInfos(won=True, moves=True),
                wrappers=[AlfredDemangler(shuffle=False)],
            )
        elif self.key != path:
            self.game.load(path)
        self.key = path
        return self.state(self.game.reset())

    def state(self, s):
        # Opaque comparison key for replay only. Never expose facts to the player.
        facts = "\n".join(sorted(map(str, s["_facts"])))
        sig = hashlib.blake2b(facts.encode(), digest_size=12).hexdigest()
        return frame(s.feedback, int(s["won"]), s.get("done", False), [int(s.moves), sig])

    def step(self, action):
        state, _, _ = self.game.step(action)
        return self.state(state)


def canonical_sci(obs):
    """The simulator enumerates equal-named room contents via Scala sets.

    Sort only runs of tab-indented sibling objects. Preserve numbered menus,
    other text and the contents of every object description.
    """
    import itertools
    import re

    # Scala sets also occur inside descriptions of jars and tabletops.
    # Split the outer list only outside parenthesized item descriptions.
    def sort_items(text):
        parts = re.split(r", (?![^()]*\))(?=an? )", text)
        return ", ".join(sorted(parts))

    def normalize(line):
        line = re.sub(r"\(containing ([^()]+)\)", lambda m: "(containing " + sort_items(m[1]) + ")", line)
        head, sep, body = line.partition(" is: ")
        if sep and body.startswith(("a ", "an ")) and body.endswith("."):
            return head + sep + sort_items(body[:-1]) + "."
        return line

    lines = []
    for indented, run in itertools.groupby(obs.splitlines(), lambda line: line.startswith("\t")):
        group = [normalize(line.rstrip()) for line in run]
        if indented and not any(line.lstrip()[:1].isdigit() for line in group):
            group.sort()
        lines.extend(group)
    return "\n".join(lines)


class Science:
    @staticmethod
    def setup():
        import scienceworld  # noqa: F401 - initialize the worker before threaded requests

    def __init__(self, slot, shared):
        from scienceworld import ScienceWorldEnv

        # A separate JVM per stream isolates the simulator's global RNG.
        self.game = ScienceWorldEnv()
        self.server = self.game.server
        self.key = None

    def reset(self, task):
        name, v = task["id"].split("/")
        self.game.envStepLimit = task["limit"]
        # The task variation is the simulator seed. Do not generate a gold path.
        self.game.load(name, int(v), "", generateGoldPath=False)
        self.server.reset()
        initial = self.step("look around")
        initial["obs"] = self.game.get_task_description().strip() + "\n" + initial["obs"]
        return initial

    def step(self, action):
        # Native step/score/completed API. Avoid building the large valid-action
        # list, inventory and look fields from the optional Python info object.
        # The outer loop charges every issued action, even a free action.
        obs = self.server.step(action)
        score = int(round(100 * self.server.getScore()))
        moves = int(self.server.getNumMoves())
        done = self.server.getCompleted() or score < 0 or moves > self.game.envStepLimit
        return frame(canonical_sci(obs), score / 100, done, [moves, score])


class ShopProducts:
    def __init__(self):
        import sqlite3

        self.db = sqlite3.connect(
            "file:" + str(ROOT / "data/webshop/products.db") + "?mode=ro&immutable=1", uri=True
        )
        self.db.execute("PRAGMA mmap_size=8589934592")

    @functools.lru_cache(maxsize=16384)
    def row(self, asin):
        import orjson

        row = self.db.execute("select price,doc from products where asin=?", (asin,)).fetchone()
        if row is None:
            raise KeyError(asin)
        return row[0], orjson.loads(row[1])

    def __getitem__(self, key):
        return self.row(key)[1]

    def __contains__(self, key):
        try:
            self.row(key)
            return True
        except KeyError:
            return False

    def get(self, key):
        # product_prices.get(asin)
        return self.row(key)[0]


class ShopSequence:
    """Lazy product sequence for the native special browsing commands."""

    def __init__(self, catalog):
        self.catalog = catalog
        self.n = catalog.db.execute("select count(*) from products").fetchone()[0]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if i >= self.n or i < 0:
            raise IndexError(i)
        asin = self.catalog.db.execute("select asin from products where rowid=?", (i + 1,)).fetchone()[0]
        return self.catalog[asin]


class WebShop:
    @staticmethod
    def setup():
        from collections.abc import Sequence

        Sequence.register(ShopSequence)
        sys.path[:0] = [str(ROOT / "data/webshop_src"), str(ROOT / "data/ws_packages")]
        import web_agent_site.envs.web_agent_text_env as web
        from flask import current_app
        from pyserini.search.lucene import LuceneSearcher
        from web_agent_site.engine import engine

        folder = ROOT / "data/webshop"
        assert (folder / "index.done").exists(), "Run scripts/webshop_index.sh"
        catalog = ShopProducts()
        goals = json.loads((folder / "goals.json").read_text())
        search = LuceneSearcher(str(folder / "indexes"))
        # Replace data loading only. Use SimServer, text browser, templates,
        # full 50-result search, clicks and reward calculations unchanged.
        web.load_products = lambda **kw: (ShopSequence(catalog), catalog, catalog, None)
        web.get_goals = lambda *a: list(goals)
        web.init_search_engine = lambda **kw: search
        # SimServer shuffles once with seed 233. Restore the already shuffled
        # table below to keep IDs exactly aligned with the exported goals.
        server = web.SimServer("http://127.0.0.1:3000", "", human_goals=True)
        server.goals = goals
        # Upstream recompiles the same HTML templates at every action.
        engine.read_html_template = functools.lru_cache(None)(engine.read_html_template)

        @functools.lru_cache(None)
        def compile_template(source):
            return current_app.jinja_env.from_string(source)

        def render(source, **kw):
            current_app.update_template_context(kw)
            return compile_template(source).render(kw)

        engine.render_template_string = render
        return server

    def __init__(self, slot, shared):
        from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv

        self.server = shared
        self.game = WebAgentTextEnv(
            observation_mode="text_rich", server=shared, session_prefix=f"slot{slot}-"
        )
        self.rng = random.Random()

    def reset(self, task):
        self.rng.seed(task["seed"])
        self.server.user_sessions.pop(self.game.session, None)
        obs, _ = self.game.reset(session=int(task["id"]))
        return self.state(obs, 0, False)

    def state(self, obs, reward, done):
        s = self.server.user_sessions[self.game.session]
        progress = [s.get("page"), s.get("keywords"), s.get("asin"), dict(s.get("options", {}))]
        return frame(obs, reward, done, progress)

    def step(self, action):
        random.setstate(self.rng.getstate())
        obs, reward, done, _ = self.game.step(action)
        self.rng.setstate(random.getstate())
        return self.state(obs, reward, done)


def serve(name):
    kind = {"alfworld": AlfWorld, "sciworld": Science, "webshop": WebShop}[name]
    # Keep Java/native diagnostic output separate from the protocol.
    pipe = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    shared = kind.setup()
    instances = {}

    def run(command):
        slot, task, actions = command
        try:
            if slot not in instances:
                instances[slot] = kind(slot, shared)
            env = instances[slot]
            states = [env.reset(task)] if task is not None else []
            for action in actions:
                if states and states[-1]["done"]:
                    break
                states.append(env.step(action))
            return [slot, states]
        except (Exception, SystemExit):
            return [slot, dict(error=traceback.format_exc())]

    with contextlib.ExitStack() as stack:
        if name == "sciworld":
            from concurrent.futures import ThreadPoolExecutor

            pool = stack.enter_context(ThreadPoolExecutor(max_workers=8))
            run_all = pool.map
        else:
            run_all = map
        for line in sys.stdin:
            commands = json.loads(line)
            reply = list(run_all(run, commands))
            pipe.write(json.dumps(reply, ensure_ascii=False) + "\n")
            pipe.flush()


if __name__ == "__main__":
    serve(sys.argv[1])
