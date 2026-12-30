import json
import subprocess

from tgte.core import ROOT


class Browser:
    def __init__(self, env="webshop"):
        self.env = env

    def __enter__(self):
        self.process = subprocess.Popen(
            [
                "scripts/env_python.sh",
                {"linktask": "webshop", "lete-alf": "alfworld"}.get(self.env, self.env),
                "-m",
                "tgte.native",
                self.env,
            ],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def send(self, commands):
        self.process.stdin.write(json.dumps(commands) + "\n")
        self.process.stdin.flush()
        result = json.loads(self.process.stdout.readline())
        if isinstance(result, dict):
            raise RuntimeError(result["error"])
        return result

    def __exit__(self, *exc):
        self.process.stdin.close()
        self.process.wait()
        self.process.stdout.close()
