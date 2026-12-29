"""Small editable PowerPoint primitives in the project's existing report format."""

from __future__ import annotations

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt

INK = "122340"
NAVY = "102446"
PAPER = "F8F9F6"
WHITE = "FFFFFF"
MUTED = "50637D"
BLUE = "254EEA"
SEA = "008474"
MINT = "43E1C1"
RED = "B54132"
ORANGE = "FF7938"
GOLD = "FFD16D"
FAINT = "D1DAE6"
LIGHT = "E8EEFF"
LIGHTMINT = "DAF4EC"
LIGHTRED = "FFE7D8"
FONT = "Noto Sans CJK SC"


def new():
    deck = Presentation()
    deck.slide_width = Pt(960)
    deck.slide_height = Pt(540)
    deck.core_properties.author = "Task Evolution"
    deck.core_properties.title = "从中途练习到完整任务 · Qwen3 多环境 GRPO 实验"
    deck.core_properties.subject = "ALFWorld、ScienceWorld 和 WebShop 的配对实验"
    return deck


def color(code):
    return RGBColor.from_string(code)


class Page:
    def __init__(self, deck, section, title, index, total=10, date="2026.12.29"):
        self.s = deck.slides.add_slide(deck.slide_layouts[6])
        fill = self.s.background.fill
        fill.solid()
        fill.fore_color.rgb = color(PAPER)
        # Match the blue fork, navy text and slim rule in the earlier report.
        self.line(45, 37, 55, 26, BLUE, 2.4)
        self.line(51, 31, 66, 31, BLUE, 2.4)
        self.line(57, 31, 62, 38, BLUE, 2.4)
        self.line(62, 38, 69, 38, ORANGE, 2.4)
        for x, y, c in [(45, 37, BLUE), (56, 25, BLUE), (67, 31, BLUE), (70, 38, ORANGE)]:
            self.dot(x, y, 5, c)
        self.text(83, 19, 143, 25, "TASK EVOLUTION", 12, INK, True)
        self.line(225, 25, 225, 39, FAINT, 1)
        self.text(242, 19, 443, 25, section, 13, BLUE, True)
        self.text(680, 19, 144, 25, date, 12, MUTED, True, "right")
        self.line(843, 25, 843, 39, FAINT, 1)
        self.text(855, 19, 62, 25, f"{index:02} / {total:02}", 12, INK, True, "right")
        self.line(42, 55, 918, 55, FAINT, 1)
        self.text(42, 69, 881, 52, title, 30, INK, True)

    def shape(self, kind, x, y, w, h, fill, edge=None, lw=1.5, name=None):
        obj = self.s.shapes.add_shape(kind, Pt(x), Pt(y), Pt(w), Pt(h))
        obj.shadow.inherit = False
        for ref in obj._element.xpath("./p:style/a:effectRef"):
            ref.set("idx", "0")
        if fill:
            obj.fill.solid()
            obj.fill.fore_color.rgb = color(fill)
        else:
            obj.fill.background()
        if edge:
            obj.line.color.rgb = color(edge)
            obj.line.width = Pt(lw)
        else:
            obj.line.fill.background()
        if name:
            obj.name = name
        return obj

    def rect(self, x, y, w, h, fill, edge=None, lw=1.5, rounding=False, name=None):
        kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounding else MSO_SHAPE.RECTANGLE
        obj = self.shape(kind, x, y, w, h, fill, edge, lw, name)
        if rounding:
            obj.adjustments[0] = min(0.21, 6 / min(w, h))
        return obj

    def oval(self, x, y, w, h, fill, edge=None, lw=1.5):
        return self.shape(MSO_SHAPE.OVAL, x, y, w, h, fill, edge, lw)

    def dot(self, x, y, d, c, edge=None):
        return self.oval(x - d / 2, y - d / 2, d, d, c, edge)

    def line(self, x, y, x2, y2, c=INK, w=1.5, arrow=False):
        obj = self.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x), Pt(y), Pt(x2), Pt(y2))
        obj.line.width = Pt(w)
        obj.line.color.rgb = color(c)
        obj.shadow.inherit = False
        for ref in obj._element.xpath("./p:style/a:effectRef"):
            ref.set("idx", "0")
        if arrow:
            tip = OxmlElement("a:tailEnd")
            tip.set("type", "triangle")
            tip.set("w", "med")
            tip.set("len", "med")
            obj._element.spPr.get_or_add_ln().append(tip)
        return obj

    def text(self, x, y, w, h, text, size=16, c=INK, bold=False, align="left", wrap=False):
        shape = self.s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
        shape.name = str(text).splitlines()[0][:64] if text else "文本"
        tf = shape.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.word_wrap = wrap
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.clear()
        for i, line in enumerate(str(text).split("\n")):
            p = tf.paragraphs[0] if not i else tf.add_paragraph()
            p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
            p.space_after = p.space_before = Pt(0)
            p.line_spacing = Pt(size * 1.35)
            run = p.add_run()
            run.text = line
            run.font.name = FONT
            run.font.bold = bold
            run.font.size = Pt(size)
            run.font.color.rgb = color(c)
            rp = run._r.get_or_add_rPr()
            rp.set("lang", "zh-CN")
            rp.set("altLang", "en-US")
            ea = OxmlElement("a:ea")
            ea.set("typeface", FONT)
            rp.append(ea)
        return shape

    def foot(self, headline, sub):
        self.rect(0, 449, 960, 91, NAVY)
        self.text(43, 459, 876, 32, headline, 18, MINT, True)
        self.text(43, 499, 876, 24, sub, 13, "D2DDEF")

    def note(self, text):
        self.s.notes_slide.notes_text_frame.text = text

    def table(self, headers, rows, widths, y=143, rh=38, highlight=(), numeric=(), middle=(), size=15):
        assert len(headers) == len(widths) and abs(sum(widths) - 876) < 0.1
        self.line(42, y + 30, 918, y + 30, INK, 1.3)
        x = 42
        for i, (label, w) in enumerate(zip(headers, widths, strict=True)):
            align = "center" if i in middle else ("right" if i in numeric else "left")
            self.text(x + 6, y - 2, w - 12, 27, label, 12.4, BLUE if i in highlight else MUTED, True, align)
            x += w
        for j, record in enumerate(rows):
            x = 42
            row_y = y + 31 + j * rh
            if len(rows) == 6 and j == 3:
                self.line(42, row_y, 918, row_y, "8D9EB4", 1.25)
            for i, (cell, w) in enumerate(zip(record, widths, strict=True)):
                align = "center" if i in middle else ("right" if i in numeric else "left")
                value, shade = cell if isinstance(cell, tuple) else (cell, BLUE if i in highlight else INK)
                self.text(
                    x + 6, row_y - 1, w - 12, rh, str(value), size, shade, i in highlight or i == 0, align
                )
                x += w
            self.line(42, row_y + rh, 918, row_y + rh, FAINT, 0.75)

    def fridge(self, x, y):
        self.rect(x + 3, y + 1, 60, 84, "BBC9F9", INK, 2, True)
        self.rect(x, y + 3, 56, 82, LIGHT, INK, 2, True)
        self.rect(x + 1.5, y + 5, 7, 77, "CAD8FF")
        self.line(x, y + 33, x + 56, y + 33, INK, 2)
        for start in (13, 43):
            self.rect(x + 42, y + start, 5, 14, BLUE, INK, 1.1, True)
        self.line(x + 10, y + 86, x + 10, y + 90, INK, 3)
        self.line(x + 48, y + 86, x + 48, y + 90, INK, 3)
        self.rect(x + 12, y + 14, 12, 9, ORANGE, INK, 1, False)

    def potato(self, x, y):
        tuber = self.oval(x, y, 74, 50, "EFB55A", INK, 2)
        tuber.rotation = 342
        body = self.oval(x + 5, y + 2, 65, 41, GOLD)
        body.rotation = 342
        for dx, dy in [(16, 21), (21, 34), (40, 22), (55, 12), (56, 28), (32, 13)]:
            self.oval(x + dx, y + dy, 4.4, 3.3, "A95E27")
        self.line(x + 12, y - 4, x + 7, y - 14, ORANGE, 2.2)
        self.line(x + 26, y - 11, x + 25, y - 22, ORANGE, 2.2)
        self.line(x + 2, y + 5, x - 8, y + 1, ORANGE, 2.2)

    def microwave(self, x, y):
        self.rect(x, y, 101, 64, "BCEDE0", INK, 2, True)
        self.rect(x + 6, y + 7, 63, 48, SEA, INK, 1.7, True)
        self.rect(x + 12, y + 13, 48, 34, NAVY)
        self.line(x + 22, y + 35, x + 38, y + 20, "6AB7A8", 2)
        self.line(x + 30, y + 39, x + 40, y + 29, "6AB7A8", 2)
        self.rect(x + 62, y + 16, 4, 30, WHITE, INK, 1, True)
        self.rect(x + 76, y + 10, 18, 8, NAVY)
        for dx in (80, 90):
            for dy in (27, 37):
                self.dot(x + dx, y + dy, 5, WHITE, INK)
        self.rect(x + 76, y + 46, 17, 7, ORANGE, INK, 1, True)
        self.line(x + 14, y + 64, x + 14, y + 69, INK, 3)
        self.line(x + 86, y + 64, x + 86, y + 69, INK, 3)

    def stove(self, x, y):
        self.rect(x, y + 19, 99, 42, "FFAB70", INK, 2, True)
        self.rect(x - 1, y + 9, 101, 29, LIGHTRED, INK, 2, True)
        for dx in (27, 71):
            self.oval(x + dx - 17, y + 14, 34, 17, INK)
            self.oval(x + dx - 12, y + 17, 24, 11, ORANGE)
            self.oval(x + dx - 7, y + 19, 14, 7, INK)
            self.dot(x + dx, y + 49, 10, WHITE, INK)
            self.line(x + dx, y + 47, x + dx, y + 44, INK, 1.3)
        self.line(x + 14, y + 62, x + 14, y + 66, INK, 3)
        self.line(x + 86, y + 62, x + 86, y + 66, INK, 3)


def potato_case(deck, example, index=2, total=10):
    c = example["decision"]
    assert c["depth"] == 3 and c["first_actions"].count("go to microwave 1") == 3
    assert all(
        (a == "go to microwave 1") == s["success"]
        for a, s in zip(c["first_actions"], example["probes"], strict=True)
    )
    page = Page(deck, "训练题示例   /   ALFWorld · 4B", "拿起土豆后，模型该去哪里加热？", index, total)
    page.text(
        43,
        126,
        867,
        32,
        "原任务要求加热一个土豆，再把它放上餐桌。四次从头尝试中，只有一次成功。",
        16,
        MUTED,
    )
    page.text(45, 185, 334, 28, "回放共同的前三步", 16, BLUE, True)
    page.fridge(72, 235)
    page.line(156, 278, 215, 278, BLUE, 2, True)
    page.potato(249, 258)
    page.text(42, 347, 130, 28, "走到并打开冰箱", 14, INK, True, "center")
    page.text(216, 347, 141, 28, "拿起 3 号土豆", 14, INK, True, "center")
    page.line(351, 278, 405, 278, INK, 2)
    page.line(405, 220, 405, 349, "8799B1", 1.6)
    page.line(405, 220, 462, 220, SEA, 2.2, True)
    page.line(405, 349, 462, 349, RED, 2.2, True)
    page.dot(405, 278, 12, INK)
    page.microwave(486, 186)
    page.stove(487, 312)
    page.text(623, 178, 286, 37, "去微波炉", 20, INK, True)
    page.text(623, 219, 287, 36, "3 次续做，3 次成功", 17, SEA, True)
    page.text(623, 306, 286, 37, "去炉头", 20, INK, True)
    page.text(623, 346, 287, 36, "1 次续做，未成功", 17, RED, True)
    page.text(
        43,
        399,
        868,
        27,
        "初始成功与失败轨迹的下一步不同。续做时只展示已发生的动作和观察，留给模型 27 步。",
        13.5,
        MUTED,
    )
    page.foot(
        "把选择留给模型，再由原环境检查结果",
        "这是同一道训练题的四次独立试做。第一步与结果相关，单个案例不能证明它是成败的唯一原因。",
    )
    page.note(
        "原题 " + example["train_id"] + "。由模型自己的第 B 条轨迹恢复前三步。原始回报为 0、1、0、0。"
    )
