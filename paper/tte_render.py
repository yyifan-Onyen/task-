"""Print the checked Markdown paper with internal citations and self-contained vector figures."""

import argparse
import logging
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
config = HERE.parent / "data/report/fonts.conf"
if config.is_file():
    os.environ.setdefault("FONTCONFIG_FILE", str(config))
os.environ.setdefault("SOURCE_DATE_EPOCH", "1798675200")

import markdown  # noqa: E402
import pymupdf  # noqa: E402
from weasyprint import HTML  # noqa: E402

if __package__:
    from .tte_zh_tables import ARTICLE, populate
else:
    from tte_zh_tables import ARTICLE, populate

TOPICS = [
    "研究论文　/　摘要",
    "研究问题与已有工作",
    "候选构造与核验",
    "实验设计",
    "方法　/　TTE",
    "实验一　/　跨模型相关",
    "实验一　/　预测误差",
    "实验一　/　题内差异",
    "实验二　/　未见智能体",
    "实验二　/　分模型结果",
    "实验三　/　交互成本",
    "实验四　/　方法消融",
    "讨论　/　覆盖与测量",
    "稳健性与结论",
    "附录 A　/　策略与成本",
    "附录 B　/　逐对结果",
    "参考文献与复现",
]
# One list per table, one-based row numbers. Entries refer to the displayed estimators, never their rank.
EMPHASIS = {
    "prediction": [6],
    "main_results": [11, 13],
    "budgets": [4, 9],
    "ablations": [1, 5, 8, 12],
    "methods": [17, 19],
}
SEPARATE = {
    "correlations": [4],
    "prediction": [8],
    "main_results": [4, 6, 12],
    "budgets": [6],
    "ablations": [5, 8, 12],
    "switches": [3],
    "methods": [3, 5, 8, 12, 15, 18],
    "pairs": [6, 10, 13, 15],
}


def citation(m):
    return '<a class="cite" href="#r' + m[1].split("–")[0] + '">' + m[0] + "</a>"


def table_classes(match):
    name = match[1]
    index = 0

    def row(_):
        nonlocal index
        index += 1
        kinds = []
        if index in EMPHASIS.get(name, []):
            kinds.append("highlight")
        if index in SEPARATE.get(name, []):
            kinds.append("group")
        return f'<tr class="{" ".join(kinds)}">'

    head, body = match[2].split("<tbody>")
    return head.replace("<table>", f'<table class="{name}">') + "<tbody>" + re.sub("<tr>", row, body)


def section(i, body):
    # Keep Markdown portable. Add internal links and print-only class names during rendering.
    html = markdown.markdown(body, extensions=["tables", "sane_lists"])
    html = re.sub(r"〔([0-9–]+)〕", citation, html)
    html = re.sub(
        r"<!-- data:(\w+) -->\s*(<table>.*?</table>)\s*<!-- /data -->", table_classes, html, flags=re.S
    )
    assert "<!-- data:" not in html
    html = html.replace("<p><img ", '<p class="figure"><img ')
    return f'<section id="part-{i}" class="p{i}" data-topic="{TOPICS[i - 1]}">{html}</section>'


def render():
    source = ARTICLE.read_text()
    if populate(source) != source:
        raise ValueError("Update paper tables with paper/tte_zh_tables.py --refresh")
    parts = source.split("<!-- page -->")
    assert len(parts) == len(TOPICS)
    fragments = "".join(section(i, body) for i, body in enumerate(parts, 1))
    css = (HERE / "tte.css").read_text()
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>任务编辑经验能否跨智能体迁移？同等交互预算下的个性化校准与候选试做</title>
<meta name="description" content="六个冻结模型在两种交互环境上的任务编辑、预测、选题与成本研究">
<style>{css}</style></head><body>{fragments}</body></html>"""
    return HTML(string=html, base_url=str(HERE)).render()


def check(doc):
    for i, page in enumerate(doc.pages, 1):
        ids = [s for s in page.anchors if s.startswith("part-")]
        blocks = [b for b in page._page_box.descendants() if b.element_tag == "section"]
        used = max((b.position_y + b.height for b in blocks), default=0) * 0.75
        # The printable rectangle is 21 to 189 mm across.
        tables = [b for b in page._page_box.descendants() if b.element_tag == "table"]
        max_right = max((b.position_x + b.width for b in tables), default=0) * 0.75
        print(f"{i:02} {','.join(ids):9} end={used:5.1f}pt  tables to {max_right:5.1f}pt")
        if ids != [f"part-{i}"] or max_right > 537:
            yield i
    if len(doc.pages) != len(TOPICS):
        yield "page count"


def verify(data):
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        assert len(doc) == len(TOPICS)
        links = [link for p in doc for link in p.get_links()]
        assert len({link.get("uri") for link in links if "uri" in link}) == 17
        assert all(link.get("uri", "https://").startswith("https://") for link in links)
        assert all(not p.get_images() for p in doc)
        assert all("�" not in p.get_text() and "\x00" not in p.get_text() for p in doc)
        for i, p in enumerate(doc, 1):
            for x0, y0, x1, y1, *_ in p.get_text("words"):
                if x0 < 50 or x1 > 545 or y1 > 834 or y0 < 8:
                    raise RuntimeError(f"Outside text box on page {i}: {x0, y0, x1, y1}")
        print(len(doc), "pages,", len(doc.get_toc()), "outline entries,", len(links), "links")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--proof", type=Path, help="Inspect a draft before checking final pagination")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    doc = render()
    errors = list(check(doc))
    if args.proof:
        doc.write_pdf(args.proof)
    else:
        if errors:
            raise RuntimeError(f"Unexpected pages or width: {errors}")
        pdf = doc.write_pdf()
        verify(pdf)
        (HERE / "TTE.pdf").write_bytes(pdf)
