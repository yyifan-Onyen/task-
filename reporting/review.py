"""QA for the local reports and their independently rendered PDFs."""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pymupdf
from fontTools.ttLib import TTFont
from playwright.sync_api import sync_playwright
from pptx import Presentation

from reporting.paper import SECTIONS
from reporting.printfile import DATA, launch
from reporting.summary import Study, pct, pp
from tgte.io import load, save


def normalized(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value).replace("−", "-").replace("\u200b", ""))


def slide_report(source, pdf, expected=None):
    deck = Presentation(source)
    fonts = {
        b: TTFont(DATA / "noto/usr/share/fonts/opentype/noto" / f"NotoSansCJK-{style}.ttc", fontNumber=2)
        for b, style in [(True, "Bold"), (False, "Regular")]
    }

    def text_width(r):
        face = fonts[bool(r.font.bold)]
        cmap = face.getBestCmap()
        advance = face["hmtx"].metrics
        total = sum(advance[cmap[ord(c)]][0] if ord(c) in cmap else face["head"].unitsPerEm for c in r.text)
        return total / face["head"].unitsPerEm * r.font.size.pt

    if expected is not None:
        assert len(deck.slides) == expected
    counts = []
    with pymupdf.open(pdf) as native:
        assert len(deck.slides) == len(native)
        for i, slide in enumerate(deck.slides):
            page = native[i]
            assert page.rect.width > 900 and page.rect.height > 500
            text = normalized(page.get_text())
            missing = []
            crowded = []
            for shape in slide.shapes:
                if not shape.has_text_frame or not shape.text_frame.text.strip():
                    continue
                assert shape.left >= 0 and shape.top >= 0
                assert (
                    shape.left + shape.width <= deck.slide_width
                    and shape.top + shape.height <= deck.slide_height
                )
                for para in shape.text_frame.paragraphs:
                    if not para.text.strip():
                        continue
                    if normalized(para.text) not in text:
                        missing.append(para.text)
                    width = sum(text_width(r) for r in para.runs)
                    if width > shape.width.pt + 1.5:
                        crowded.append([para.text, round(width - shape.width.pt, 1)])
            assert slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip()
            counts.append(dict(page=i + 1, shapes=len(slide.shapes), missing=missing, crowded=crowded))
            if missing or crowded:
                print("Check slide", i + 1, missing, crowded)
    for f in fonts.values():
        f.close()
    return counts


def browser_report(file, preparation=False):
    with sync_playwright() as runtime:
        browser = launch(runtime)
        page = browser.new_page(viewport={"width": 1180, "height": 920})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: errors.append(r.url) if r.url.startswith("http") else None)
        page.route("https://**/*", lambda route: route.abort())
        page.route("http://**/*", lambda route: route.abort())
        page.goto(Path(file).resolve().as_uri())
        page.evaluate("document.fonts.ready")
        assert page.evaluate(
            """() => [...document.querySelectorAll('nav a')].every(a => document.querySelector(a.hash)!==null)"""
        )
        assert page.locator("article.paper").count() >= 3
        assert page.locator("details").count() == 3
        for line in page.locator("summary").all():
            line.click()
        assert page.locator("details[open] .act").count() == 15
        numbers = []
        if not preparation:
            for key in ["blocks", "joint_ci", "ci"]:
                page.locator("#ci-choice").select_option(key)
                assert page.evaluate(
                    """key=>[...document.querySelectorAll('.range')].every(node => node.textContent===node.getAttribute('data-'+key))""",
                    key,
                )
                assert page.evaluate(
                    """()=>[...document.querySelectorAll('.interval i')].every(n=>parseFloat(n.style.left)>=-.01 && parseFloat(n.style.left)+parseFloat(n.style.width)<=100.01)"""
                )
            values = page.locator("#family-cell option").evaluate_all("options=>options.map(o=>o.value)")
            assert len(values) == 8
            for value in values:
                page.locator("#family-cell").select_option(value)
                _, env, pop = value.split("/")
                count = page.locator("#family-rows tr").count()
                total = page.locator("#family-rows td:nth-child(2)").evaluate_all(
                    "c=>c.reduce((x,k)=>x+Number(k.textContent),0)"
                )
                assert total == (
                    1819 if pop == "full" else dict(alfworld=134, sciworld=240, webshop=500)[env]
                )
                numbers.append([value, count, total])
        widths = {}
        for w in [320, 360, 600, 768, 920, 1280]:
            page.set_viewport_size({"width": w, "height": 980})
            clip = page.evaluate("document.documentElement.scrollWidth-window.innerWidth")
            wide = page.evaluate(
                """() => [...document.querySelectorAll('h1,h2,h3,footer,header,p,details,figure,.episode')].filter(n=>n.scrollWidth>n.clientWidth+1).map(n=>n.tagName)"""
            )
            assert clip <= 1 and not wide, (w, clip, wide)
            widths[w] = clip
        assert not errors, errors
        browser.close()
    return dict(widths=widths, details=3, scopes=numbers)


def pdf_report(pdf, directory, tag):
    folder = directory / tag
    folder.mkdir(exist_ok=True, parents=True)
    with pymupdf.open(pdf) as doc:
        for i, sheet in enumerate(doc):
            assert "�" not in sheet.get_text()
            for word in sheet.get_text("words"):
                x1, y1, x2, y2 = word[:4]
                assert (
                    x1 >= 0 and y1 >= 0 and x2 <= sheet.rect.width + 0.5 and y2 <= sheet.rect.height + 0.5
                ), (i + 1, word)
            scale = 1 if tag == "slides" else 1.1
            sheet.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).save(folder / f"{i + 1:02}.png")
        return [sheet.get_text() for sheet in doc]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reports", type=Path, default=Path("docs/report"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--checks", type=Path, default=Path("runs/checks/publications"))
    args = p.parse_args()
    base = args.reports
    args.checks.mkdir(parents=True, exist_ok=True)
    record = dict()
    source = Study(args.results)
    record["slides"] = slide_report(base / "TGTE-slides.pptx", base / "TGTE-slides.pdf", source.slide_pages)
    record["web"] = browser_report(base / "TGTE-report.html")
    assert len(load(args.results / "audit.json")["evaluation"]) == 80
    for name in ["slides", "report"]:
        pages = pdf_report(base / f"TGTE-{name}.pdf", args.checks, name)
        if name == "report":
            assert len(pages) == len(SECTIONS) - int(source.control is None)
        first = normalized(pages[0])
        for m, e in source.cells:
            for arm in ("base", "baseline", "self", "reference"):
                assert normalized(pct(source.rate(m, e, arm)["success"], 2)) in first, (name, m, e, arm)
            assert normalized(pp(source.effect(m, e)["delta"])) in first
        record[name + "_pages"] = len(pages)
    save(args.checks / "quality.json", record)
    assert all(not x["crowded"] and not x["missing"] for x in record["slides"])
    print("Print, numerical, text, table and offline interaction checks passed.")
