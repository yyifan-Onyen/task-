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

source = (HERE / "lete.md").read_text()
# Only web citations should be clickable in the standalone PDF.
source = re.sub(r"\[([^\]]+)\]\(\.\./results/lete/([^)]+)\)", r"\1（\2）", source)
pages = []
for i, section in enumerate(source.split("<!-- page -->")):
    html = markdown.markdown(section, extensions=["tables", "sane_lists"])
    pages.append(f'<section class="p{i + 1}">{html}</section>')
css = (HERE / "paper.css").read_text().replace(
    "LGTE     /     WEBSHOP", "LETE   /   WEBSHOP   +   ALFWORLD"
).replace("任务演化与成功率预测", "任务演化与难度控制").replace(".p1 h2", ".cover h2") + (
    HERE / "lete.css"
).read_text()
doc = HTML(
    string=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>根据试做成绩选择可执行的改法 · LETE</title><style>{css}</style></head>
<body>{"".join(pages)}</body></html>""",
    base_url=str(HERE),
).render()
doc.write_pdf(HERE / "LETE.pdf")
print(f"{len(doc.pages)} pages")
