"""Builds report/Technical_Report.docx from the result files.

Every number in the report is read from results/ at build time, so the report
cannot drift away from the experiments. Re-run after any experiment changes:
    .venv\\Scripts\\python report\\build_report.py
The prose in section_*.py-style blocks below is a DRAFT: the team must read,
check and rewrite it in their own words before submission.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "Technical_Report.docx"


def J(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def exists(p):
    return Path(p).exists()


# ------------------------------------------------------------------ helpers
doc = Document()
for s in doc.sections:
    s.page_height, s.page_width = Cm(29.7), Cm(21.0)
    s.left_margin = s.right_margin = Cm(2.5)
    s.top_margin = s.bottom_margin = Cm(2.3)
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.15
for lvl, size in ((1, 16), (2, 13), (3, 11.5)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name = "Calibri"
    h.font.size = Pt(size)
    h.font.bold = True
    h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True

_fig_no = [0]
_tab_no = [0]


def _runs(p, text):
    """Very small markdown: **bold**, *italic*, `code`."""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(10)
        elif part.startswith("*"):
            p.add_run(part[1:-1]).italic = True
        else:
            p.add_run(part)
    return p


def H(text, lvl=1):
    doc.add_heading(text, lvl)


def P(text, align=None):
    p = _runs(doc.add_paragraph(), text)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def B(items, style="List Bullet"):
    for it in items:
        _runs(doc.add_paragraph(style=style), it)


def N(items):
    B(items, "List Number")


def _shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def T(rows, header, caption=None, widths=None, font=9.5):
    if caption:
        _tab_no[0] += 1
        c = doc.add_paragraph()
        c.add_run(f"Table {_tab_no[0]}. ").bold = True
        _runs(c, caption)
        c.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(h))
        r.bold = True
        r.font.size = Pt(font)
        _shade(cell, "DCE6F1")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            _runs(cells[i].paragraphs[0], str(v))
            for r in cells[i].paragraphs[0].runs:
                r.font.size = Pt(font)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def F(path, caption, width=15.5):
    path = Path(path)
    if not path.exists():
        P(f"*[Figure missing: {path.name}, run the scripts/notebook first]*")
        return
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    _fig_no[0] += 1
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.add_run(f"Figure {_fig_no[0]}. ").bold = True
    _runs(c, caption)
    for r in c.runs:
        r.font.size = Pt(9.5)


def TODO(text):
    p = doc.add_paragraph()
    r = p.add_run(f"[TO DO BY THE TEAM: {text}]")
    r.bold = True
    r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def f3(x):
    return f"{x:.3f}"


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


sys.path.insert(0, str(ROOT))
