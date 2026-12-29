"""Install the upstream text simulator (no browser driver or trajectory data)."""

import concurrent.futures
import json
import subprocess
from pathlib import Path

SHA = "64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd"
ROOT = Path("data/webshop_src")


def fetch(url):
    return subprocess.check_output(["curl", "-fsSL", "--max-time", "60", "--retry", "4", url])


def download(entry):
    rel = entry["path"]
    path = ROOT / rel
    if path.exists() and path.stat().st_size == entry["size"]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    data = fetch(f"https://raw.githubusercontent.com/princeton-nlp/WebShop/{SHA}/{rel}")
    assert len(data) == entry["size"]
    path.write_bytes(data)
    print(path, flush=True)


if __name__ == "__main__":
    entries = json.loads(
        fetch(f"https://api.github.com/repos/princeton-nlp/WebShop/git/trees/{SHA}?recursive=1")
    )["tree"]
    entries = [
        e
        for e in entries
        if e["type"] == "blob"
        and (
            e["path"] == "LICENSE.md"
            or e["path"].startswith("web_agent_site/")
            and e["path"].endswith((".py", ".html"))
        )
    ]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(download, entries))
