"""Public short WebShop instructions for the k=3,4 ablation, excluding prior target products."""

import re
from concurrent.futures import ProcessPoolExecutor

from tgte.browser import Browser
from tgte.candidates import search
from tgte.core import contains, digest, goals, norm, product, read, seeds, write
from tgte.link_pool import BASE, RUN
from tgte.linked import listed_order, upper_price

# Closed vocabulary of item nouns. Keep qualifiers from the instruction, in order.
NOUNS = set(
    """
adapter amplifier bag bags balm bars basket bed binoculars bookcase booster bottle bottles brush
cabinet cable camera candle candles case cereal chair charger chips cleaner clock cologne comb
computer concealer conditioner console cookies crackers cream creamer decorations deodorant desk
desktop display dryer earbuds earpiece eyeliner eyeshadow floss frame headphones headset keyboard
kit lamp lamps light lipstick lotion machine mascara mask milk mirror mist monitor monocular mouse
nightstand oil organizer pencils perfume phone player polish popcorn powder projector protector rack
radio razor receiver remover sauce scissors screen scrub serum shampoo shaver shirt snacks speaker
speakers spray stand table tablet tattoo tea telescope toothbrush toothpaste toppers treatment
tripod tv underwear watch webcam yogurt
""".split()
)
FILLER = set(
    """
i m am would like please want need trying looking locking find me some a an the my add to order buy that
with in for is are of it be which should can you could get and has have on also from at this made give
must comes make there s d by pair get something help goes put
""".split()
)


def extract(text, phrases):
    goal = text.split(", and price lower than ")[0]
    if "price lower than" in goal or re.search(r"\b(or|not|without|avoid|except|instead|no)\b", goal):
        return None
    words = norm(goal).split()
    content = [w for w in words if w not in FILLER]
    if any(len(w) < 2 for w in content):
        return None
    if not 2 <= len(content) <= 6:
        return None
    anchors = [w for w in content if w in NOUNS]
    if not anchors:
        return None
    # Retain exact multiword requirements (e.g. "gluten free") when they
    # appear in the instruction. Never add a phrase from hidden metadata.
    terms = []
    remaining = list(words)
    while remaining:
        phrase = next((p for p in phrases if remaining[: len(p)] == p), [remaining[0]])
        word = " ".join(phrase)
        if word not in FILLER and word not in terms:
            terms.append(word)
        remaining = remaining[len(phrase) :]
    if len(terms) < 2:
        return None
    return dict(terms=terms, title=anchors[0], navigation="verify-v2")


def candidates():
    previous = [BASE, RUN / "extra.json", "configs/pilot.json", "configs/excluded-goals.json"]
    used = {goals()[int(i)]["asin"] for file in previous for i in read(file)}
    entries = {}
    seen = {tuple(sorted(norm(" ".join(t["terms"])).split())) for file in previous[:2] for t in seeds(file)}
    vocabulary = {"easy to use", "easy to install", "easy to carry", "easy to clean", "easy to assemble"}
    vocabulary.update(norm(v) for f in previous[:2] for t in seeds(f) for v in t["terms"])
    vocabulary.update(norm(attr) for g in goals() for attr in g["attributes"])
    phrases = sorted([s.split() for s in vocabulary if " " in s], key=lambda p: (-len(p), p))
    for i, g in sorted(enumerate(goals()), key=lambda z: digest([20261229, "extension", z[0]])):
        text = g["instruction_text"]
        if (
            g["goal_options"]
            or g["asin"] in used
            or not text.endswith(f"price lower than {g['price_upper']:.2f} dollars")
        ):
            continue
        t = extract(text, phrases)
        if (
            not t
            or tuple(sorted(norm(" ".join(t["terms"])).split())) in seen
            or not contains(g["name"], t["title"])
        ):
            continue
        seen.add(tuple(sorted(norm(" ".join(t["terms"])).split())))
        used.add(g["asin"])
        entries[str(i)] = t
    return entries


def available(tasks):
    result = []
    with Browser() as browser:
        for t in tasks:
            routes = search(browser, t, order_fn=listed_order)
            if len({upper_price(product(a)) for a in routes}) >= 2:
                result.append(t["id"])
    return result


if __name__ == "__main__":
    entries = candidates()
    path = RUN / "extension-proposals.json"
    write(path, entries)
    tasks = seeds(path)
    print("Candidate tasks", len(tasks), flush=True)
    with ProcessPoolExecutor(6) as pool:
        valid = {k for group in pool.map(available, [tasks[i::6] for i in range(6)]) for k in group}
    write(RUN / "extension.json", {k: v for k, v in entries.items() if k in valid})
    print("Two or more prices", len(valid))
