"""Cross-check logged on-policy interactions with native reference paths.

Use one training trace from each family where available. No gold actions.
"""

import argparse
import random
import sys

from tgte.io import load, save
from tgte.native import canonical_sci, frame
from tgte.splits import ALF_ROOT, ROOT


def ordinary_alf(tr):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

    random.seed(tr["task"]["seed"])
    game = textworld.start(
        str(ALF_ROOT / tr["task"]["id"]),
        request_infos=textworld.EnvInfos(won=True, moves=True),
        wrappers=[AlfredDemangler(shuffle=False)],
    )
    try:
        from tgte.native import AlfWorld

        yield AlfWorld.state(None, game.reset())
        for s in tr["steps"]:
            state, _, _ = game.step(s["action"])
            yield AlfWorld.state(None, state)
    finally:
        game.close()


def ordinary_sci(tr):
    from scienceworld import ScienceWorldEnv

    game = ScienceWorldEnv("", envStepLimit=tr["task"]["limit"])
    name, v = tr["task"]["id"].split("/")
    game.load(name, int(v), "")
    try:
        obs, info = game.reset()
        yield frame(
            game.get_task_description().strip() + "\n" + canonical_sci(obs).strip(),
            info["score"] / 100,
            False,
            [info["moves"], info["score"]],
        )
        for s in tr["steps"]:
            obs, _, done, info = game.step(s["action"])
            yield frame(canonical_sci(obs), info["score"] / 100, done, [info["moves"], info["score"]])
    finally:
        game.close()


def ordinary_webshop(tr):
    # Check that the unmodified Flask renderer, click paths and reward engine
    # reproduce each page and score. Only the persistent product loader is reused.
    sys.path[:0] = [str(ROOT / "data/webshop_src"), str(ROOT / "data/ws_packages")]
    from web_agent_site.engine import engine

    from tgte.native import WebShop

    render = engine.render_template_string
    if not hasattr(ordinary_webshop, "server"):
        ordinary_webshop.server = WebShop.setup()
    engine.render_template_string = render
    game = WebShop(0, ordinary_webshop.server)
    yield game.reset(tr["task"])
    for s in tr["steps"]:
        yield game.step(s["action"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("env", choices=["alfworld", "sciworld", "webshop"])
    parser.add_argument("--size", default="4b")
    parser.add_argument("--take", type=int, default=10)
    args = parser.parse_args()
    sources = []
    seen = set()
    for path in sorted((ROOT / "runs" / args.size / args.env / "train").glob("*.json.gz")):
        for tr in load(path):
            label = tr["task"]["family"], tr["steps"][-1]["state"]["success"]
            if label not in seen:
                seen.add(label)
                sources.append(tr)
            if len(sources) >= args.take:
                break
        if len(sources) >= args.take:
            break
    assert sources
    check = {"alfworld": ordinary_alf, "sciworld": ordinary_sci, "webshop": ordinary_webshop}[args.env]
    log = []
    for tr in sources:
        frames = list(check(tr))
        expected = [tr["initial"]] + [s["state"] for s in tr["steps"]]
        diff = [(i, x, y) for i, (x, y) in enumerate(zip(frames, expected)) if x != y]
        assert len(frames) == len(expected)
        log.append(dict(id=tr["task"]["id"], steps=len(tr["steps"]), disagreements=diff))
        print(tr["task"]["id"], len(frames), len(diff), flush=True)
    save(ROOT / "runs/logs" / f"native_{args.env}_{args.size}.json", log)
    print("disagreements", sum(len(t["disagreements"]) for t in log))


if __name__ == "__main__":
    main()
