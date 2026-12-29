"""Portable, offline HTML and A4 printing with the same subset CJK fonts."""

from __future__ import annotations

import base64
import hashlib
import os
from html.parser import HTMLParser
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from playwright.sync_api import sync_playwright

from tgte.splits import ROOT

DATA = ROOT / "data/report"


class Glyphs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.content = set(chr(i) for i in range(32, 127))
        self.content.update("−—△Δ…×→✓＋，。个组同题结果较高较低相等单次成功计数所选训练种子估计区间")

    def handle_data(self, data):
        self.content.update(data)


def embed_fonts(html):
    parser = Glyphs()
    parser.feed(html)
    codes = sorted(ord(c) for c in parser.content)
    css = []
    notice = []
    for weight, title in [(400, "Regular"), (700, "Bold")]:
        path = DATA / "noto/usr/share/fonts/opentype/noto" / f"NotoSansCJK-{title}.ttc"
        key = hashlib.sha256(str((codes, title, path.stat().st_size)).encode()).hexdigest()[:18]
        dest = DATA / "font-subsets" / f"{key}.woff2"
        dest.parent.mkdir(exist_ok=True, parents=True)
        face = TTFont(path, fontNumber=2, lazy=True)
        assert face["name"].getDebugName(1) == "Noto Sans CJK SC"
        if not notice:
            notice.append(face["name"].getDebugName(0))
            notice.append(face["name"].getDebugName(13))
        if not dest.exists():
            opts = subset.Options()
            opts.layout_features = ["kern", "liga", "tnum", "pnum"]
            opts.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14]
            sub = subset.Subsetter(options=opts)
            sub.populate(unicodes=codes)
            sub.subset(face)
            face.flavor = "woff2"
            face.save(dest)
        face.close()
        url = base64.b64encode(dest.read_bytes()).decode()
        css.append(
            "@font-face{font-family:TGTE;font-weight:%d;font-display:swap;src:url(data:font/woff2;base64,%s) format('woff2')}"
            % (weight, url)
        )
    raw = (
        (DATA / "noto/usr/share/doc/fonts-noto-cjk/copyright")
        .read_text()
        .split("License: SIL-1.1")[-1]
        .split("License: GPL-3+")[0]
    )
    notice.append("\n".join("" if line.strip() == "." else line.strip() for line in raw.splitlines()))
    block = (
        "/* Noto Sans CJK SC. Subset for this document.\n" + "\n".join(notice) + "\n*/\n" + "\n".join(css)
    )
    return html.replace("/* FONT_SOURCE */", block)


def launch(runtime):
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(DATA / "browser"))
    os.environ.setdefault("FONTCONFIG_FILE", str(DATA / "fonts.conf"))
    lib = DATA / "office/usr/lib/x86_64-linux-gnu"
    if lib.exists() and str(lib) not in os.environ.get("LD_LIBRARY_PATH", ""):
        os.environ["LD_LIBRARY_PATH"] = str(lib) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    shells = sorted(
        Path(os.environ["PLAYWRIGHT_BROWSERS_PATH"]).glob(
            "chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell"
        )
    )
    executable = str(shells[-1]) if shells else None
    return runtime.chromium.launch(headless=True, executable_path=executable, env=dict(os.environ))


def print_pdf(htmlfile, pdfpath, verify=True):
    """Check page fit before writing. Leave all output local and block network calls."""
    with sync_playwright() as runtime:
        browser = launch(runtime)
        page = browser.new_page(viewport={"width": 1200, "height": 1200})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda req: (
                errors.append("Unexpected request " + req.url) if req.url.startswith("http") else None
            ),
        )
        page.route("https://**/*", lambda route: route.abort())
        page.route("http://**/*", lambda route: route.abort())
        page.goto(Path(htmlfile).resolve().as_uri())
        page.evaluate("document.fonts.ready")
        page.emulate_media(media="print")
        page.evaluate("document.fonts.ready")
        diagnostics = page.evaluate("""() => [...document.querySelectorAll('article.paper')].map(a => {
            const b=a.getBoundingClientRect();
            const top=a.querySelector('footer').getBoundingClientRect().top;
            const bottom=a.querySelector('.content').getBoundingClientRect().bottom;
            const clipped=[...a.querySelectorAll('.scroll')].filter(el=>el.scrollWidth>el.clientWidth+1);
            return [a.id,Math.round(top-bottom),a.scrollWidth-a.clientWidth,clipped.length,Math.round(b.height)]
        })""")
        print(
            "Print area (space above footer in px, excess width, wide tables, height)",
            diagnostics,
            flush=True,
        )
        if verify:
            assert diagnostics and all(
                h >= 7 and w <= 1 and not clipped for _, h, w, clipped, _ in diagnostics
            )
            assert not errors, errors
            assert page.evaluate("document.fonts.check('16px TGTE', '训练实验')")
        page.pdf(
            path=str(pdfpath), print_background=True, prefer_css_page_size=True, tagged=True, outline=True
        )
        page.emulate_media(media="screen")
        for w in (360, 768, 1280):
            page.set_viewport_size({"width": w, "height": 980})
            clipped = page.evaluate("""() => document.documentElement.scrollWidth-window.innerWidth""")
            if verify:
                assert clipped <= 1, (w, clipped)
        if verify:
            assert not errors, errors
        browser.close()
    import pymupdf

    with pymupdf.open(str(pdfpath)) as pdf:
        if verify:
            assert len(pdf) == len(diagnostics), (len(pdf), len(diagnostics))
            for sheet in pdf:
                assert sheet.rect.width > 580 and "�" not in sheet.get_text()
        print("Exported", len(pdf), "A4 pages to", pdfpath)
