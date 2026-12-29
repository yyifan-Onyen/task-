import sys
import time

from tgte.envs import EnvPool
from tgte.splits import tasks

name = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
if n <= 0 or n % 4:
    raise ValueError("Check whole groups of four")
pool = tasks(name, "dev")
acts = {
    "alfworld": ["go to countertop 1", "inventory", "look"],
    "sciworld": ["open door to kitchen", "go to kitchen", "inventory", "look around"],
    "webshop": ["search[green tea]"],
}[name]
with EnvPool(name, workers=1) as env:
    commands = [(i, pool[(i // 4) % len(pool)], acts) for i in range(n)]
    for j in range(4):
        t = time.monotonic()
        result = env.send(commands)
        print("took", time.monotonic() - t)
        if j == 0:
            first = result
            print(str(result[0])[:1850])
        else:
            matches = sum(result[i] == first[i] for i in result)
            print("replay", matches, "/", n)
            if matches != n:
                raise RuntimeError(f"{name} development replay changed across resets")
        same = sum(result[i] == result[(i // 4) * 4] for i in result)
        print("same group", same, "/", n)
        if same != n:
            raise RuntimeError(f"{name} development reset produced unequal group histories")
    for i in range(5):
        t = time.monotonic()
        env.send([(slot, None, [acts[0]]) for slot in range(n)])
        print("step", time.monotonic() - t)
