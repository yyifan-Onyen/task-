"""Typeset the Chinese paper with Markdown, WeasyPrint and Noto CJK."""

import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
config = HERE.parent / "data/report/fonts.conf"
if config.exists():
    os.environ.setdefault("FONTCONFIG_FILE", str(config))

import markdown  # noqa: E402
from weasyprint import HTML  # noqa: E402

source = (HERE / "lgte.md").read_text()
# Only web citations should be clickable in the standalone PDF.
source = re.sub(r"\[([^\]]+)\]\(\.\./results/lgte/([^)]+)\)", r"\1（\2）", source)
pages = []
for i, section in enumerate(source.split("<!-- page -->")):
    html = markdown.markdown(section, extensions=["tables", "sane_lists"])
    pages.append(f'<section class="p{i + 1}">{html}</section>')
css = (HERE / "paper.css").read_text()
doc = HTML(
    string=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>用下单前的内部状态预测购物任务难度 · LGTE</title><style>{css}</style></head>
<body>{"".join(pages)}</body></html>""",
    base_url=str(HERE),
).render()
doc.write_pdf(HERE / "LGTE.pdf")
print(f"{len(doc.pages)} pages")
