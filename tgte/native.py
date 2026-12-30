"""Native WebShop browser. A private copy of each session's instruction keeps variants isolated."""

import functools
import json
import os
import random
import sys
import traceback

from tgte.core import ROOT, instruction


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

    def reset(self, task, edit, seed):
        self.rng.seed(seed)
        self.server.user_sessions.pop(self.game.session, None)
        idx = int(task["id"])
        original = self.server.goals[idx]
        self.server.goals[idx] = dict(original, instruction_text=instruction(task, edit))
        try:
            obs, _ = self.game.reset(session=idx)
        finally:
            self.server.goals[idx] = original
        return self.state(obs, 0, False)

    def state(self, obs, reward, done):
        s = self.server.user_sessions[self.game.session]
        url = self.game.browser.current_url
        page = url.split("/")[3]
        if page == "item_sub_page":
            page = url.split("/")[8].lower()
        return dict(
            obs=obs.strip(),
            page=page,
            asin=s["asin"],
            options=dict(s["options"]),
            query=s["keywords"],
            native=float(reward),
            done=bool(done),
        )

    def step(self, action):
        random.setstate(self.rng.getstate())
        obs, reward, done, _ = self.game.step(action)
        self.rng.setstate(random.getstate())
        return self.state(obs, reward, done)


def serve():
    pipe = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    kind = WebShop
    if sys.argv[1:] == ["alfworld"]:
        from tgte.house import Household

        kind = Household
    elif sys.argv[1:] == ["lete-alf"]:
        from tgte.lete_house import EditedHouse

        kind = EditedHouse
    elif sys.argv[1:] == ["linktask"]:
        from tgte.linked import LinkedShop

        kind = LinkedShop
    shared = kind.setup()
    instances = {}
    for line in sys.stdin:
        reply = []
        try:
            for slot, reset, actions in json.loads(line):
                if slot not in instances:
                    instances[slot] = kind(slot, shared)
                env = instances[slot]
                frames = [env.reset(*reset)] if reset else []
                for action in actions:
                    if frames and frames[-1]["done"]:
                        break
                    frames.append(env.step(action))
                reply.append(frames)
        except Exception:
            reply = {"error": traceback.format_exc()}
        pipe.write(json.dumps(reply, ensure_ascii=False) + "\n")
        pipe.flush()


if __name__ == "__main__":
    serve()
