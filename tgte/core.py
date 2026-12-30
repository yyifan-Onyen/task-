"""Public requirements and outcome scoring. Also runs under Python 3.8."""

import hashlib
import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K, N, M, TEMPERATURE = 12, 8, 4, 0.9


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def norm(s):
    return " ".join(re.findall(r"[^\W_]+", s.casefold()))


def contains(s, phrase):
    return bool(norm(phrase)) and " " + norm(phrase) + " " in " " + norm(s) + " "


def evidence(p):
    return {"title": p["Title"], "features": "\n".join(p["BulletPoints"]), "description": p["Description"]}


def price(p):
    # The server samples a latent transaction price. Use the displayed upper end instead.
    return round(100 * float(p["Price"].split("$")[-1]))


def order(p, options):
    return dict(asin=p["asin"], cents=price(p), options=options, **evidence(p))


def meets(o, edit):
    if isinstance(edit, list):
        return all(meets(o, e) for e in edit)
    field, v = edit["field"], edit["value"]
    if field == "max_cents":
        return o["cents"] <= v
    if field in ("title", "features", "description"):
        return contains(o[field], v)
    if field == "phrase":
        return any(contains(o[k], v) for k in ("title", "features", "description"))
    if field == "option":
        return o["options"].get(edit["key"], "").casefold() == v.casefold()
    raise ValueError(field)


def passes(task, o, edit=None):
    if not o or o["cents"] >= task["below"]:
        return False
    if "title" in task and not contains(o["title"], task["title"]):
        return False
    return all(meets(o, dict(field="phrase", value=v)) for v in task["terms"]) and (
        edit is None or meets(o, edit)
    )


def sentence(e):
    if isinstance(e, list):
        return " ".join(sentence(item) for item in e)
    if e["field"] == "max_cents":
        return "The listed price must be at most ${:.2f}.".format(e["value"] / 100)
    if e["field"] == "option":
        return 'Select the {} option "{}".'.format(e["key"], e["value"])
    if e["field"] in ("title", "features", "description"):
        return 'The {} must include the phrase "{}".'.format(e["field"], e["value"])
    if e["field"] == "phrase":
        return 'The title, features or description must also contain "{}".'.format(e["value"])
    raise ValueError(e)


def instruction(t, edit=None):
    base = (
        t["original"]
        + ". Required phrases in the title, features or description: "
        + ", ".join('"{}"'.format(v) for v in t["terms"])
        + ". Ignore case and punctuation. For price ranges use the higher price."
    )
    if "title" in t:
        base += ' The product title must contain "{}".'.format(t["title"])
    return base if edit is None else base + " " + sentence(edit)


@lru_cache(None)
def goals():
    return read(ROOT / "data/webshop/goals.json")


def seeds(path):
    used = {goals()[i]["asin"] for i in read(ROOT / "configs/excluded-goals.json")}
    tasks = []
    for key, entry in read(path).items():
        terms = entry if isinstance(entry, list) else entry["terms"]
        g = goals()[int(key)]
        text = g["instruction_text"]
        if (
            g["asin"] in used
            or g["goal_options"]
            or not all(contains(text, v) for v in terms)
            or not text.endswith("price lower than {:.2f} dollars".format(g["price_upper"]))
        ):
            raise ValueError((key, text, terms))
        tasks.append(
            dict(
                id=key,
                original=text,
                terms=terms,
                below=round(100 * g["price_upper"]),
                category=g["category"],
            )
        )
        if isinstance(entry, dict):
            if "title" in entry:
                assert contains(text, entry["title"])
                tasks[-1]["title"] = entry["title"]
            if "navigation" in entry:
                assert entry["navigation"] in ("verify-v1", "verify-v2")
                tasks[-1]["navigation"] = entry["navigation"]
        used.add(g["asin"])
    return tasks


@lru_cache(None)
def db():
    return sqlite3.connect(
        "file:" + str(ROOT / "data/webshop/products.db") + "?mode=ro&immutable=1", uri=True
    )


@lru_cache(8192)
def product(asin):
    return json.loads(db().execute("SELECT doc FROM products WHERE asin=?", (asin,)).fetchone()[0])


def load_spec(file):
    spec = read(file)
    checksum = spec.pop("sha256")
    if checksum != digest(spec):
        raise ValueError(f"Changed pool in {file}")
    return spec
