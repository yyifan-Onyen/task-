"""Build the editable Chinese manuscript from the checked paper, including Word equations."""

import argparse
import re
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pymupdf
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.text import WD_TAB_ALIGNMENT as Tab
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor
from lxml import etree, html

if __package__:
    from .tte_render import ARTICLE, HERE, TOPICS, render, section
else:
    from tte_render import ARTICLE, HERE, TOPICS, render, section

INK, DARK, TEAL, MUTED = "162D3F", "102B40", "00676B", "435B69"
WIDTH = Mm(168)
# size, leading, space before/after, color, sans, bold
STYLES = {
    "Normal": (10.5, 17.1, 0, 7.5, INK, False, False),
    "Compact": (10, 16.3, 0, 7.5, INK, False, False),
    "Paper Title": (23, 33, 5, 6, DARK, True, True),
    "Heading 1": (17, 26, 0, 12, DARK, True, True),
    "Heading 2": (11.5, 18.5, 13, 5, TEAL, True, True),
    "subtitle": (14.5, 22, 0, 6, TEAL, True, False),
    "byline": (9.5, 14, 0, 12, MUTED, True, False),
    "keywords": (9, 14, 3, 10, MUTED, True, False),
    "label": (9, 13.5, 7, 4.5, "173C50", True, True),
    "note": (9, 13.7, 5, 8, MUTED, True, False),
    "caption": (9, 13.7, 4, 8, MUTED, True, False),
    "equation": (11.5, 30, 10, 10, "134A51", False, False),
    "Reference Item": (8.5, 11.8, 0, 3.2, INK, True, False),
    "Table Cell": (8.5, 11.8, 0, 0, INK, True, False),
    "Running Text": (8.5, 13, 0, 0, MUTED, True, False),
}


def put(parent, tag, **attrs):
    child = OxmlElement(tag)
    for k, v in attrs.items():
        child.set(qn(k if ":" in k else "w:" + k), str(v))
    parent.append(child)
    return child


def typeface(item, sans=True):
    item.font.name = "DejaVu Sans" if sans else "DejaVu Serif"
    fonts = item.element.get_or_add_rPr().rFonts
    for attr in list(fonts.attrib):
        if "theme" in attr.lower():
            del fonts.attrib[attr]
    fonts.set(qn("w:eastAsia"), "Noto Sans CJK SC" if sans else "Noto Serif CJK SC")


def styles(doc):
    for name, (size, leading, before, after, color, sans, bold) in STYLES.items():
        if name not in doc.styles:
            doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH).base_style = doc.styles["Normal"]
        style = doc.styles[name]
        typeface(style, sans)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.size, style.font.bold = Pt(size), bold
        fmt = style.paragraph_format
        fmt.line_spacing, fmt.space_before, fmt.space_after = Pt(leading), Pt(before), Pt(after)
        fmt.widow_control = True
        fmt.keep_with_next = name in {"Paper Title", "Heading 1", "Heading 2", "label"}
        fmt.keep_together = name not in {"Normal", "Compact"}
        fmt.alignment = Align.JUSTIFY if name in {"Normal", "Compact", "note", "caption"} else Align.LEFT
    put(doc.styles["Paper Title"].element.pPr, "w:outlineLvl", val=0)
    normal = doc.styles["Normal"].element
    put(normal.rPr, "w:lang", val="en-US", eastAsia="zh-CN")
    for tag in ("autoSpaceDE", "autoSpaceDN", "snapToGrid"):
        normal.pPr.spacing.addprevious(put(normal.pPr, f"w:{tag}", val=0))
    doc.settings.element.find(qn("w:themeFontLang")).set(qn("w:eastAsia"), "zh-CN")


def field(p, name, fallback):
    put(p.add_run()._r, "w:fldChar", fldCharType="begin")
    put(p.add_run()._r, "w:instrText").text = name
    put(p.add_run()._r, "w:fldChar", fldCharType="separate")
    p.add_run(fallback).bold = True
    put(p.add_run()._r, "w:fldChar", fldCharType="end")


def setup(title, subtitle):
    doc = Document()
    meta = doc.core_properties
    meta.title, meta.subject = title, subtitle
    meta.author, meta.comments, meta.language = "TTE", "", "zh-CN"
    meta.created = meta.modified = datetime(2026, 12, 31)
    styles(doc)
    page = doc.sections[0]
    page.page_width, page.page_height = Mm(210), Mm(297)
    page.left_margin = page.right_margin = page.top_margin = Mm(21)
    page.bottom_margin = Mm(19)
    page.header_distance, page.footer_distance = Mm(9), Mm(8)
    page._sectPr.remove(page._sectPr.find(qn("w:docGrid")))
    for part, edge in [(page.header, "bottom"), (page.footer, "top")]:
        p = part.paragraphs[0]
        p.style = "Running Text"
        rule = put(p._p.get_or_add_pPr(), "w:pBdr")
        p.paragraph_format.tab_stops.add_tab_stop(WIDTH, Tab.RIGHT)
        put(rule, f"w:{edge}", val="single", space=5, sz=5, color="AAC5C5")
        if edge == "bottom":
            mark = p.add_run("TTE     /     WEBSHOP    +    ALFWORLD")
            mark.bold, mark.font.color.rgb = True, RGBColor.from_string(TEAL)
            put(mark._r.rPr, "w:spacing", val=18)
            p.add_run("\t跨智能体的任务编辑迁移")
        else:
            p.add_run("六模型实验     /     2026 年 12 月\t")
            field(p, "PAGE", "1")
            p.add_run("    /    ")
            field(p, "NUMPAGES", str(len(TOPICS)))
    return doc


def inline(p, node):
    """Preserve text in DOM order, including anchor display text and tails."""
    if node.text:
        p.add_run(node.text)
    for el in node:
        assert len(el) == 0, el.tag
        r = p.add_run(el.text)
        if el.tag in {"b", "strong"}:
            typeface(r)
            r.bold, r.font.color.rgb = True, RGBColor.from_string("143F51")
        elif el.tag == "i":
            r.italic = True
        elif el.tag in {"sub", "sup"}:
            setattr(r.font, "subscript" if el.tag == "sub" else "superscript", True)
        elif el.tag == "code":
            r.font.name, r.font.size = "DejaVu Sans Mono", Pt(8.5)
        elif el.tag == "a":
            href = el.get("href")
            link = put(p._p, "w:hyperlink")
            if href.startswith("#"):
                link.set(qn("w:anchor"), href[1:])
                r.font.superscript = True
                typeface(r)
                r.font.color.rgb = RGBColor.from_string(TEAL)
            else:
                assert href.startswith("https://")
                link.set(qn("r:id"), p.part.relate_to(href, RT.HYPERLINK, is_external=True))
                r.font.color.rgb = RGBColor.from_string("144F68")
            link.append(r._r)
        else:
            raise ValueError(el.tag)
        if el.tail:
            p.add_run(el.tail)


def references(doc, ol):
    for i, li in enumerate(ol, 1):
        p = doc.add_paragraph(style="Reference Item")
        fmt = p.paragraph_format
        fmt.left_indent, fmt.first_line_indent = Mm(6.7), -Mm(6.7)
        fmt.tab_stops.add_tab_stop(Mm(6.7))
        put(p._p, "w:bookmarkStart", id=i, name=li.get("id"))
        r = p.add_run(f"{i}.\t")
        r.bold, r.font.color.rgb = True, RGBColor.from_string(TEAL)
        inline(p, li)
        put(p._p, "w:bookmarkEnd", id=i)


def math_text(parent, text):
    if not text:
        return
    # Office treats vertical bars as logical OR in some math imports. Keep them literal,
    # and keep brackets as math tokens so that other readers do not print escape marks.
    for token in re.split(r"([(){}])", text):
        if not token:
            continue
        r = put(parent, "m:r")
        prop = put(r, "m:rPr")
        if token in "(){}":
            put(prop, "m:sty", **{"m:val": "p"})
        else:
            put(prop, "m:nor")
        put(r, "m:t", **{"xml:space": "preserve"}).text = token


def equation(doc, node):
    p = doc.add_paragraph(style="equation")
    put(p._p.get_or_add_pPr(), "w:shd", fill="EEF6F5", val="clear")
    tabs = p.paragraph_format.tab_stops
    tabs.add_tab_stop(WIDTH // 2, Tab.CENTER)
    tabs.add_tab_stop(WIDTH - Mm(2), Tab.RIGHT)
    p.add_run("\t")
    obj = put(p._p, "m:oMath")
    pending = node.text
    for el in node:
        if el.tag == "span":
            math_text(obj, pending.rstrip())
            r = p.add_run("\t" + el.text)
            typeface(r)
            r.font.size, r.font.color.rgb = Pt(9), RGBColor.from_string(TEAL)
            return
        assert el.tag in ("sub", "sup")
        n = 3 if pending.endswith("min") else 1
        math_text(obj, pending[:-n])
        script = put(obj, "m:s" + el.tag.title())
        math_text(put(script, "m:e"), pending[-n:])
        math_text(put(script, "m:" + el.tag), el.text)
        pending = el.tail
    raise ValueError("Missing equation number")


def layout():
    """Use the print renderer for numeric column widths and 360 dpi copies of its plots."""
    doc = render()
    widths, plots = {}, {}
    with pymupdf.open(stream=doc.write_pdf(), filetype="pdf") as pdf:
        preview = pdf[0].get_pixmap(matrix=pymupdf.Matrix(0.35, 0.35)).tobytes("jpg")
        for i, page in enumerate(doc.pages):
            for box in page._page_box.descendants():
                if box.element_tag == "table" and hasattr(box, "column_widths"):
                    widths[box.element.get("class")] = [Pt(x * 0.75) for x in box.column_widths]
                if box.element_tag == "img":
                    x, y = box.content_box_x(), box.content_box_y()
                    clip = [a * 0.75 for a in (x, y, x + box.width, y + box.height)]
                    pix = pdf[i].get_pixmap(matrix=pymupdf.Matrix(5, 5), clip=clip)
                    plots[box.element.get("src")] = pix.tobytes("png")
    return widths, plots, preview


def table(doc, node, widths, page):
    """Fixed columns keep decimal points aligned when a long caption is edited."""
    rows = node.xpath(".//tr")
    t = doc.add_table(rows=len(rows), cols=len(widths))
    t.autofit = False
    compact = page in {11, 12, 15, 16}
    pad = 2 if page in {12, 15} else 2.7 if page in {7, 9} or compact else 3.65
    border = put(t._tbl.tblPr, "w:tblBorders")
    t._tbl.tblPr.tblLayout.addprevious(border)
    for edge, color, size in (("top", "3C767A", 8), ("bottom", "91B1B5", 6), ("insideH", "D4DFE3", 3)):
        put(border, "w:" + edge, val="single", sz=size, color=color)
    margin = put(t._tbl.tblPr, "w:tblCellMar")
    t._tbl.tblPr.find(qn("w:tblLook")).addprevious(margin)
    for side in ("top", "left", "bottom", "right"):
        val = pad if side in {"top", "bottom"} else (1.7 if compact else 3)
        put(margin, f"w:{side}", w=round(20 * val), type="dxa")
    put(t._tbl.tblPr, "w:tblCaption", val=node.getprevious().text_content())
    for col, w in zip(t.columns, widths, strict=True):
        col.width = w
    for i, (row, tr) in enumerate(zip(t.rows, rows, strict=True)):
        pr = row._tr.get_or_add_trPr()
        put(pr, "w:cantSplit")
        if not i:
            put(pr, "w:tblHeader")
        highlight = "highlight" in tr.get("class", "")
        group = "group" in tr.get("class", "")
        bg = "E6F1F0" if not i else "E3F2EF" if highlight else "FFFFFF" if i % 2 else "F7F9FA"
        for cell, td, w in zip(row.cells, tr, widths, strict=True):
            cell.width = w
            cp = cell._tc.get_or_add_tcPr()
            if group:
                put(put(cp, "w:tcBorders"), "w:top", val="single", sz=6, color="71989E")
            put(cp, "w:shd", val="clear", fill=bg)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.style = "Table Cell"
            if "right" in td.get("style", ""):
                p.alignment = Align.RIGHT
            if compact:
                p.paragraph_format.line_spacing = Pt(11.45)
            r = p.add_run(td.text_content())
            r.font.size = Pt(8 if compact else 8.5)
            if not i or highlight:
                r.bold = True
                r.font.color.rgb = RGBColor.from_string("084F54" if highlight else "103745")


def compose(parts, widths, plots):
    doc = setup(parts[0][0].text, parts[0][1].text)
    for i, part in enumerate(parts, 1):
        for j, node in enumerate(part):
            cls = node.get("class", "Normal")
            if node.tag == "table":
                table(doc, node, widths[cls], i)
            elif node.tag == "ol":
                references(doc, node)
            elif cls == "equation":
                equation(doc, node)
            elif cls == "figure":
                p = doc.add_paragraph()
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.keep_with_next = True
                p.alignment = Align.CENTER
                s = p.add_run().add_picture(BytesIO(plots[node[0].get("src")]), width=WIDTH)
                s._inline.docPr.set("descr", node[0].get("alt"))
            else:
                heading = {
                    "h1": "Paper Title",
                    "h2": "Heading 2" if i == 1 else "Heading 1",
                    "h3": "Heading 2",
                }
                assert node.tag in {*heading, "p"}
                if node.tag == "p" and cls == "Normal" and i in {4, 6, 7, 9, 10, 11, 12, 13, 17}:
                    cls = "Compact"
                p = doc.add_paragraph(style=heading.get(node.tag, cls))
                if i > 1 and j == 0:
                    p.paragraph_format.page_break_before = True
                if j == 1 and node.tag == "h3":
                    p.paragraph_format.space_before = Pt(0)
                if j and part[j - 1].tag == "table" and cls != "note":
                    p.paragraph_format.space_before = Pt(8)
                inline(p, node)
    return doc


def archive(doc, preview):
    # Clear template statistics and use the same styles for older and newer Word readers.
    props = etree.Element(
        "Properties",
        nsmap={None: "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"},
    )
    etree.SubElement(props, "Pages").text = str(len(TOPICS))
    etree.SubElement(props, "Application").text = "python-docx"
    # ZIP timestamps are fixed for repeatable builds.
    tmp, out = BytesIO(), BytesIO()
    doc.save(tmp)
    with ZipFile(tmp) as src, ZipFile(out, "w") as dst:
        for name in sorted(src.namelist()):
            item = ZipInfo(name, date_time=(2026, 12, 31, 0, 0, 0))
            data = src.read(name)
            if name == "docProps/thumbnail.jpeg":
                data = preview
            if name == "docProps/app.xml":
                data = etree.tostring(props, encoding="utf-8", xml_declaration=True)
            if name == "word/stylesWithEffects.xml":
                data = src.read("word/styles.xml")
            dst.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return out.getvalue()


def verify(data, parts):
    """Check all visible text in reading order, each cell, all equations, references and artwork."""
    doc = Document(BytesIO(data))
    with ZipFile(BytesIO(data)) as z:
        assert z.testzip() is None
        root = etree.fromstring(z.read("word/document.xml"))
    tables = [t for part in parts for t in part.iter("table")]
    assert len(doc.tables) == len(tables) == 14
    for t, node in zip(doc.tables, tables, strict=True):
        for row, tr in zip(t.rows, node.xpath(".//tr"), strict=True):
            assert [c.text for c in row.cells] == [td.text_content() for td in tr]
    assert len(doc.inline_shapes) == 4 and len(list(root.iter(qn("m:oMath")))) == 6
    refs = {el.get(qn("w:name")) for el in root.iter(qn("w:bookmarkStart"))}
    assert refs == {f"r{i}" for i in range(1, 18)}
    links = []
    for el in root.iter(qn("w:hyperlink")):
        dest = el.get(qn("w:anchor"))
        if dest:
            assert dest in refs
            links.append("#" + dest)
        else:
            links.append(doc.part.rels[el.get(qn("r:id"))].target_ref)
    assert links == [el.get("href") for part in parts for el in part.iter("a")]
    for part in parts:
        for n, li in enumerate(part.iter("li"), 1):
            li.text = f"{n}." + li.text
    text = "".join(el.text or "" for el in root.iter(qn("w:t"), qn("m:t")))
    source = "".join(part.text_content() for part in parts)
    assert "".join(source.split()) == "".join(text.split())
    print(len(doc.paragraphs), "paragraphs, 14 tables, 6 equations, 4 plots,", len(links), "links verified")


def build(dest):
    blocks = ARTICLE.read_text().split("<!-- page -->")
    parts = [html.fromstring(section(i, body)) for i, body in enumerate(blocks, 1)]
    widths, plots, preview = layout()
    data = archive(compose(parts, widths, plots), preview)
    verify(data, parts)
    dest.write_bytes(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, default=HERE / "TTE.docx")
    build(cli.parse_args().output)
