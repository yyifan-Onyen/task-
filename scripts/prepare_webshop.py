"""Build the full upstream WebShop human-goal split and Lucene input once.

Run under the WebShop interpreter. Keep a read-only product table so that
parallel environments need not each load the entire raw JSON into RAM.
"""

import json
import random
import sqlite3
import sys
from pathlib import Path

import orjson

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "data/webshop_src"), str(ROOT / "data/ws_packages")]
from web_agent_site.engine import engine  # noqa: E402


def build():
    catalog = ROOT / "data/catalog"
    out = ROOT / "data/webshop"
    out.mkdir(exist_ok=True, parents=True)
    (out / "resources").mkdir(exist_ok=True)
    engine.DEFAULT_ATTR_PATH = str(catalog / "items_ins_v2.json")
    engine.HUMAN_ATTR_PATH = str(catalog / "items_human_ins.json")
    random.seed(233)
    products, _, prices, _ = engine.load_products(str(catalog / "items_shuffle.json"), human_goals=True)
    from web_agent_site.engine.goal import get_goals

    goals = get_goals(products, prices, human_goals=True)
    random.seed(233)
    random.shuffle(goals)
    print(f"{len(products)} products / {len(goals)} human instructions", flush=True)
    assert len(products) > 1_000_000 and len(goals) > 10_000
    (out / "goals.json").write_text(json.dumps(goals, ensure_ascii=False))
    db = sqlite3.connect(out / "products.tmp")
    db.execute("PRAGMA journal_mode=off")
    db.execute("PRAGMA synchronous=off")
    db.execute("PRAGMA cache_size=-1000000")
    db.execute("DROP TABLE IF EXISTS products")
    db.execute("CREATE TABLE products(asin TEXT PRIMARY KEY, price REAL, doc BLOB)")
    with (out / "resources/documents.jsonl").open("wb") as f:
        for i, p in enumerate(products):
            option_text = ", and ".join(
                f"{key}: {', '.join(values)}" for key, values in p.get("options", {}).items()
            )
            # Upstream convert_product_file_format.py. Lucene indexes only
            # contents. Full product dictionaries are fetched from SQLite.
            text = " ".join([p["Title"], p["Description"], p["BulletPoints"][0], option_text]).lower()
            f.write(orjson.dumps(dict(id=p["asin"], contents=text)) + b"\n")
            db.execute(
                "INSERT INTO products VALUES (?,?,?)", (p["asin"], prices[p["asin"]], orjson.dumps(p))
            )
            if i % 100000 == 0:
                print(i, flush=True)
    db.commit()
    assert db.execute("select count(*) from products").fetchone()[0] == len(products)
    db.close()
    (out / "products.tmp").replace(out / "products.db")
    (out / "metadata.json").write_text(json.dumps(dict(products=len(products), goals=len(goals), seed=233)))


if __name__ == "__main__":
    build()
