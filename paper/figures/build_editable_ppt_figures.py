"""Build 100% natively editable 2-slide PowerPoint (Figure 1 & Figure 2) for Paper 2,
export lossless vector PDFs via PowerPoint/LibreOffice, and crop tightly via PyMuPDF."""
from pathlib import Path
import re
import subprocess

import fitz  # PyMuPDF
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
PPTX_PATH = HERE / "paper2_figures_editable.pptx"
FIG1_PDF = HERE / "comppoe-intro.pdf"
FIG2_PDF = HERE / "comppoe-architecture.pdf"
PREVIEW_DIR = Path(
    r"C:\Users\ran\.gemini\antigravity\brain\be5acf03-9d99-4fe5-9b7b-bb5498932bb0\scratch\ppt_previews"
)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

FONT = "Arial"

# Clean ACL academic palette
C_INK = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_BORDER = RGBColor(0x64, 0x74, 0x8B)
C_LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_CHIP_BG = RGBColor(0xF1, 0xF5, 0xF9)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

C_BLUE_BG = RGBColor(0xE0, 0xEE, 0xFF)
C_BLUE_BD = RGBColor(0x25, 0x63, 0xEB)
C_BLUE_DK = RGBColor(0x1D, 0x4E, 0xD8)

C_GREEN_BG = RGBColor(0xE6, 0xF4, 0xEA)
C_GREEN_BG2 = RGBColor(0xD1, 0xFA, 0xE5)
C_GREEN_BD = RGBColor(0x15, 0x80, 0x3D)
C_GREEN_DK = RGBColor(0x16, 0x65, 0x34)

C_AMBER_BG = RGBColor(0xFE, 0xF3, 0xDC)
C_AMBER_BG2 = RGBColor(0xFD, 0xE6, 0xBA)
C_AMBER_BD = RGBColor(0xB4, 0x53, 0x09)
C_AMBER_DK = RGBColor(0x92, 0x40, 0x0E)

C_ROSE_BG = RGBColor(0xFD, 0xE2, 0xE2)
C_ROSE_BD = RGBColor(0xB9, 0x1C, 0x1C)
C_ROSE_DK = RGBColor(0x99, 0x1B, 0x1B)

C_ARROW = RGBColor(0x33, 0x41, 0x55)

_SUB_TOKEN_RE = re.compile(r"(_\{[^}]+\}|_[A-Za-z0-9])")


def set_no_shadow(shape):
    shape.shadow.inherit = False


def _add_formatted_runs(p, line, font_pt, bold, italic, color):
    """Support clean native PowerPoint subscripts via `_D` or `_{...}` markup."""
    parts = _SUB_TOKEN_RE.split(line)
    for part in parts:
        if not part:
            continue
        is_sub = part.startswith("_")
        txt = part[2:-1] if part.startswith("_{") else (part[1:] if is_sub else part)
        run = p.add_run()
        run.text = txt
        run.font.name = FONT
        run.font.size = Pt(font_pt)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
        if is_sub:
            run._r.get_or_add_rPr().set("baseline", "-25000")


def add_round_rect(
    slide,
    x,
    y,
    w,
    h,
    text="",
    fill=C_WHITE,
    border=C_BORDER,
    border_pt=1.25,
    font_pt=14,
    bold=False,
    italic=False,
    color=C_INK,
    align=PP_ALIGN.CENTER,
    valign=MSO_ANCHOR.MIDDLE,
    radius=0.14,
    dashed=False,
    margin=(0.04, 0.04, 0.02, 0.02),
):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    set_no_shadow(shp)
    if shp.adjustments:
        shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
        if dashed:
            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin[0])
    tf.margin_right = Inches(margin[1])
    tf.margin_top = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])
    if text:
        for idx, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            _add_formatted_runs(p, line, font_pt, bold, italic, color)
    return shp


def add_textbox(
    slide,
    x,
    y,
    w,
    h,
    text,
    font_pt=14,
    bold=False,
    italic=False,
    color=C_INK,
    align=PP_ALIGN.CENTER,
    valign=MSO_ANCHOR.MIDDLE,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        _add_formatted_runs(p, line, font_pt, bold, italic, color)
    return tb


def add_diamond(
    slide, x, y, w, h, text, fill=C_BLUE_BG, border=C_BLUE_BD, font_pt=12, bold=True
):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.DIAMOND, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    set_no_shadow(shp)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = border
    shp.line.width = Pt(1.4)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.01)
    tf.margin_right = Inches(0.01)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        _add_formatted_runs(p, line, font_pt, bold, False, C_INK)
    return shp


def _set_arrow_ends(connector, head=True, tail=False, arrow_len="med", arrow_w="med"):
    ln = connector.line._get_or_add_ln()
    for tag in ("a:tailEnd", "a:headEnd"):
        existing = ln.find(qn(tag))
        if existing is not None:
            ln.remove(existing)
    if tail:
        el = OxmlElement("a:headEnd")
        el.set("type", "triangle")
        el.set("w", arrow_w)
        el.set("len", arrow_len)
        ln.append(el)
    if head:
        el = OxmlElement("a:tailEnd")
        el.set("type", "triangle")
        el.set("w", arrow_w)
        el.set("len", arrow_len)
        ln.append(el)


def add_arrow(
    slide,
    x1,
    y1,
    x2,
    y2,
    color=C_ARROW,
    width_pt=1.5,
    head=True,
    tail=False,
    dashed=False,
):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    set_no_shadow(conn)
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    if dashed:
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    _set_arrow_ends(conn, head=head, tail=tail)
    return conn


def add_line(slide, x1, y1, x2, y2, color=C_BORDER, width_pt=1.2, dashed=False):
    return add_arrow(
        slide, x1, y1, x2, y2, color=color, width_pt=width_pt, head=False, tail=False, dashed=dashed
    )


def add_poly_arrow(slide, pts, color=C_ARROW, width_pt=1.45, dashed=False):
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        is_last = i == len(pts) - 2
        add_arrow(
            slide,
            x1,
            y1,
            x2,
            y2,
            color=color,
            width_pt=width_pt,
            head=is_last,
            tail=False,
            dashed=dashed,
        )


def build_slide1_fig1(prs):
    """Slide 1: Figure 1 (Single-Column ACL Figure: Task Example + Complementarity)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    ox, oy = 2.05, 0.35

    add_textbox(
        slide, ox, oy, 9.2, 0.45,
        "(a) Multi-Intent SLU Task Example",
        font_pt=20, bold=True, color=C_INK,
    )

    add_textbox(slide, ox + 0.0, oy + 0.62, 1.45, 0.46, "Intents", font_pt=16, bold=True, color=C_INK, align=PP_ALIGN.LEFT)
    add_textbox(slide, ox + 0.0, oy + 1.54, 1.45, 0.50, "Utterance", font_pt=16, bold=True, color=C_INK, align=PP_ALIGN.LEFT)
    add_textbox(slide, ox + 0.0, oy + 2.58, 1.45, 0.48, "Slots (BIO)", font_pt=16, bold=True, color=C_INK, align=PP_ALIGN.LEFT)

    toks = ["list", "airports", "in", "la", "and", "list", "la"]
    bios = ["O", "O", "O", "B-city", "O", "O", "B-city"]
    widths = [0.84, 1.24, 0.72, 0.90, 0.86, 0.84, 0.90]
    gap = 0.21
    xs = []
    cur = ox + 1.58
    for w in widths:
        xs.append(cur)
        cur += w + gap

    c1_x = xs[0] - 0.12
    c1_w = (xs[3] + widths[3]) - xs[0] + 0.24
    add_round_rect(slide, c1_x, oy + 1.42, c1_w, 0.76, fill=None, border=C_AMBER_BD, border_pt=1.35, radius=0.14, dashed=True)
    c2_x = xs[5] - 0.12
    c2_w = (xs[6] + widths[6]) - xs[5] + 0.24
    add_round_rect(slide, c2_x, oy + 1.42, c2_w, 0.76, fill=None, border=C_AMBER_BD, border_pt=1.35, radius=0.14, dashed=True)

    i1_cx = c1_x + c1_w / 2.0
    i2_cx = c2_x + c2_w / 2.0
    add_round_rect(slide, i1_cx - 0.78, oy + 0.60, 1.56, 0.48, text="airport", fill=C_BLUE_BG, border=C_BLUE_BD, border_pt=1.5, font_pt=16, bold=True, color=C_BLUE_DK, radius=0.22)
    add_round_rect(slide, i2_cx - 0.68, oy + 0.60, 1.36, 0.48, text="city", fill=C_BLUE_BG, border=C_BLUE_BD, border_pt=1.5, font_pt=16, bold=True, color=C_BLUE_DK, radius=0.22)
    add_arrow(slide, i1_cx, oy + 1.42, i1_cx, oy + 1.10, color=C_AMBER_BD, width_pt=1.6)
    add_arrow(slide, i2_cx, oy + 1.42, i2_cx, oy + 1.10, color=C_AMBER_BD, width_pt=1.6)

    for tok, bio, tx, tw in zip(toks, bios, xs, widths):
        is_city = bio != "O"
        add_round_rect(
            slide, tx, oy + 1.54, tw, 0.52, text=tok,
            fill=C_ROSE_BG if is_city else C_CHIP_BG,
            border=C_ROSE_BD if is_city else C_BORDER, border_pt=1.35 if is_city else 1.15,
            font_pt=16, bold=is_city, color=C_ROSE_DK if is_city else C_INK, radius=0.20,
        )
        add_round_rect(
            slide, tx, oy + 2.56, tw, 0.50, text=bio,
            fill=C_AMBER_BG2 if is_city else C_AMBER_BG,
            border=C_AMBER_BD if is_city else RGBColor(0xD9, 0x9B, 0x52),
            border_pt=1.4 if is_city else 1.1,
            font_pt=15, bold=is_city, color=C_AMBER_DK if is_city else C_INK, radius=0.20,
        )
        cx = tx + tw / 2.0
        add_arrow(slide, cx, oy + 2.06, cx, oy + 2.54, color=C_ARROW, width_pt=1.35)

    add_textbox(slide, xs[3] - 0.15, oy + 3.07, widths[3] + 0.30, 0.28, "occ = 1", font_pt=13, italic=True, color=C_ROSE_DK)
    add_textbox(slide, xs[6] - 0.15, oy + 3.07, widths[6] + 0.30, 0.28, "occ = 2", font_pt=13, italic=True, color=C_ROSE_DK)

    add_line(slide, ox + 0.05, oy + 3.45, ox + 9.15, oy + 3.45, color=C_BORDER, width_pt=1.3, dashed=True)

    add_textbox(slide, ox, oy + 3.57, 9.2, 0.45, "(b) Complementary Views on One Frozen LLM", font_pt=20, bold=True, color=C_INK)

    p_y = oy + 4.10
    p_w = 4.30
    p_h = 1.94
    l_x = ox + 0.10
    r_x = ox + 4.80

    # Left: View D
    add_round_rect(slide, l_x, p_y, p_w, p_h, fill=C_LIGHT_BG, border=C_GREEN_BD, border_pt=1.4, radius=0.08, dashed=True)
    add_textbox(slide, l_x + 0.1, p_y + 0.06, p_w - 0.2, 0.36, "View D (Parallel Tagger)", font_pt=16, bold=True, color=C_GREEN_DK)
    add_round_rect(slide, l_x + 0.28, p_y + 0.46, p_w - 0.56, 0.42, text="Parallel Scoring (BIO-CRF)", fill=C_GREEN_BG, border=C_GREEN_BD, border_pt=1.2, font_pt=14.5, color=C_INK, radius=0.20)
    cw = 1.12
    cgap = 0.20
    cstart = l_x + (p_w - (3 * cw + 2 * cgap)) / 2.0
    for idx, lbl in enumerate(["I_1  ✓", "I_2  ✓", "I_3  ✓"]):
        add_round_rect(slide, cstart + idx * (cw + cgap), p_y + 1.00, cw, 0.44, text=lbl, fill=C_GREEN_BG2, border=C_GREEN_BD, border_pt=1.2, font_pt=15, bold=True, color=C_GREEN_DK, radius=0.20)
    add_textbox(slide, l_x + 0.1, p_y + 1.51, p_w - 0.2, 0.36, "No Early Stopping (K=3 & Empty ✓)", font_pt=14, bold=True, color=C_INK)

    # Right: View G
    add_round_rect(slide, r_x, p_y, p_w, p_h, fill=C_LIGHT_BG, border=C_AMBER_BD, border_pt=1.4, radius=0.08, dashed=True)
    add_textbox(slide, r_x + 0.1, p_y + 0.06, p_w - 0.2, 0.36, "View G (Generative Parser)", font_pt=16, bold=True, color=C_AMBER_DK)
    add_round_rect(slide, r_x + 0.28, p_y + 0.46, p_w - 0.56, 0.42, text="Autoregressive (Slots → Intents)", fill=C_AMBER_BG, border=C_AMBER_BD, border_pt=1.2, font_pt=14.5, color=C_INK, radius=0.20)
    add_round_rect(slide, r_x + 0.34, p_y + 1.00, 1.54, 0.44, text="I_1, I_2  ✓", fill=C_AMBER_BG2, border=C_AMBER_BD, border_pt=1.2, font_pt=15, bold=True, color=C_AMBER_DK, radius=0.20)
    add_arrow(slide, r_x + 1.91, p_y + 1.22, r_x + 2.38, p_y + 1.22, color=C_ARROW, width_pt=1.6)
    add_round_rect(slide, r_x + 2.42, p_y + 1.00, 1.54, 0.44, text="I_3  ✗ (stop)", fill=C_ROSE_BG, border=C_ROSE_BD, border_pt=1.3, font_pt=14.5, bold=True, color=C_ROSE_DK, radius=0.20)
    add_textbox(slide, r_x + 0.1, p_y + 1.51, p_w - 0.2, 0.36, "Strong Joint Spans & Context ✓", font_pt=14, bold=True, color=C_INK)

    # Bottom CompPoE bar
    bar_y = p_y + p_h + 0.26
    add_arrow(slide, l_x + p_w / 2.0, p_y + p_h, l_x + p_w / 2.0, bar_y - 0.02, color=C_ARROW, width_pt=1.7)
    add_arrow(slide, r_x + p_w / 2.0, p_y + p_h, r_x + p_w / 2.0, bar_y - 0.02, color=C_ARROW, width_pt=1.7)
    add_round_rect(
        slide, ox + 0.10, bar_y, 9.00, 0.52,
        text="CompPoE:  Margin PoE  +  Optional Subset Consensus",
        fill=C_BLUE_BG, border=C_BLUE_BD, border_pt=1.6,
        font_pt=16.5, bold=True, color=C_BLUE_DK, radius=0.18,
    )


def build_slide2_fig2(prs):
    """Slide 2: Figure 2 (Two-Column ACL Architecture Overview) — zero overlaps, true subscripts."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    ox, oy = 0.16, 0.55

    # Horizontal layout across 13.00 in (x = 0.16 .. 13.16):
    # (a) Input:      x=0.16, w=1.78  (right=1.94)
    # gap 0.24
    # (b) Frozen LLM: x=2.18, w=3.24  (right=5.42)
    # gap 0.44  (generous clean space for "BIO-CRF & Intent")
    # (c) Candidates: x=5.86, w=2.50  (right=8.36)
    # gap 0.18
    # (d) Diamond:    x=8.54, w=1.18  (right=9.72)
    # gap 0.16
    # (d) Boxes:      x=9.88, w=1.66  (right=11.54)
    # gap 0.20
    # Final Frame:    x=11.74, w=1.42 (right=13.16)

    # --- (a) Input Utterance x ---
    ax, aw = ox, 1.78
    add_round_rect(slide, ax, oy + 1.65, aw, 2.22, fill=C_WHITE, border=C_BORDER, border_pt=1.4, radius=0.08)
    add_textbox(slide, ax + 0.03, oy + 1.73, aw - 0.06, 0.34, "Input Utterance", font_pt=13.5, bold=True, color=C_INK)

    rows_tok = [
        [("m80", True, 0.46), ("aircraft,", False, 0.72), ("list", False, 0.38)],
        [("airports,", False, 0.72), ("how", False, 0.42), ("many", False, 0.46)],
        [("dh8", True, 0.46), ("flights", False, 0.64)],
    ]
    ry = oy + 2.18
    for r_items in rows_tok:
        tot_w = sum(w for _, _, w in r_items) + 0.045 * (len(r_items) - 1)
        tx = ax + (aw - tot_w) / 2.0
        for txt, hl, tw in r_items:
            add_round_rect(
                slide, tx, ry, tw, 0.37, text=txt,
                fill=C_ROSE_BG if hl else C_CHIP_BG,
                border=C_ROSE_BD if hl else C_BORDER,
                border_pt=1.25 if hl else 0.95,
                font_pt=11.2, bold=hl, color=C_ROSE_DK if hl else C_INK,
                radius=0.18, margin=(0.01, 0.01, 0.01, 0.01),
            )
            tx += tw + 0.045
        ry += 0.49

    # --- (b) Single Frozen LLM Backbone ---
    bx, bw = 2.18, 3.24
    add_round_rect(slide, bx, oy + 0.06, bw, 5.24, fill=C_LIGHT_BG, border=C_BORDER, border_pt=1.5, radius=0.05, dashed=True)
    add_textbox(
        slide, bx + 0.06, oy + 0.14, bw - 0.12, 0.50,
        "Single Frozen LLM Backbone\n(7B–8B, 17.9 GiB bf16)",
        font_pt=13.5, bold=True, color=C_INK,
    )

    # View D card
    vd_x, vd_y, vd_w, vd_h = bx + 0.13, oy + 0.76, bw - 0.26, 2.04
    add_round_rect(slide, vd_x, vd_y, vd_w, vd_h, fill=C_GREEN_BG, border=C_GREEN_BD, border_pt=1.45, radius=0.09)
    add_textbox(
        slide, vd_x + 0.04, vd_y + 0.08, vd_w - 0.08, 0.54,
        "View D: Two-Read Tagger\n(LoRA-D, rank 16)",
        font_pt=13.5, bold=True, color=C_GREEN_DK,
    )
    add_textbox(
        slide, vd_x + 0.04, vd_y + 0.67, vd_w - 0.08, 0.24,
        "causal attention (Read 2 sees all Read 1)",
        font_pt=10.5, italic=True, color=C_MUTED,
    )
    add_poly_arrow(
        slide,
        [(vd_x + 0.55, vd_y + 1.15), (vd_x + 0.55, vd_y + 0.96), (vd_x + 2.43, vd_y + 0.96), (vd_x + 2.43, vd_y + 1.15)],
        color=C_GREEN_DK, width_pt=1.25,
    )
    sy = vd_y + 1.17
    add_round_rect(slide, vd_x + 0.10, sy, 0.88, 0.44, "Read 1: x", fill=C_WHITE, border=C_GREEN_BD, border_pt=1.1, font_pt=11.5, color=C_INK)
    add_round_rect(slide, vd_x + 1.09, sy, 0.78, 0.44, "Intents", fill=C_WHITE, border=C_GREEN_BD, border_pt=1.1, font_pt=11.5, color=C_INK)
    add_round_rect(slide, vd_x + 1.98, sy, 0.88, 0.44, "Read 2: x", fill=C_WHITE, border=C_GREEN_BD, border_pt=1.1, font_pt=11.5, bold=True, color=C_GREEN_DK)
    add_arrow(slide, vd_x + 0.98, sy + 0.22, vd_x + 1.08, sy + 0.22, color=C_GREEN_DK, width_pt=1.1)
    add_arrow(slide, vd_x + 1.87, sy + 0.22, vd_x + 1.97, sy + 0.22, color=C_GREEN_DK, width_pt=1.1)
    add_textbox(slide, vd_x + 0.04, vd_y + 1.68, vd_w - 0.08, 0.28, "Exact joint NLL (BIO-CRF + Bernoulli)", font_pt=11.0, color=C_INK)

    # View G card
    vg_x, vg_y, vg_w, vg_h = bx + 0.13, oy + 3.04, bw - 0.26, 2.04
    add_round_rect(slide, vg_x, vg_y, vg_w, vg_h, fill=C_AMBER_BG, border=C_AMBER_BD, border_pt=1.45, radius=0.09)
    add_textbox(
        slide, vg_x + 0.04, vg_y + 0.08, vg_w - 0.08, 0.54,
        "View G: Slots-First Parser\n(LoRA-G, rank 16)",
        font_pt=13.5, bold=True, color=C_AMBER_DK,
    )
    gy = vg_y + 0.82
    add_round_rect(slide, vg_x + 0.08, gy, 0.78, 0.58, "1. Slots", fill=C_WHITE, border=C_AMBER_BD, border_pt=1.1, font_pt=11.3, color=C_INK, margin=(0.01, 0.01, 0.01, 0.01))
    add_round_rect(slide, vg_x + 0.97, gy, 0.86, 0.58, "2. Intents", fill=C_WHITE, border=C_AMBER_BD, border_pt=1.1, font_pt=11.3, color=C_INK, margin=(0.01, 0.01, 0.01, 0.01))
    add_round_rect(slide, vg_x + 1.94, gy, 0.96, 0.58, "Lazy\nAutomaton", fill=C_WHITE, border=C_AMBER_BD, border_pt=1.1, font_pt=10.8, bold=True, color=C_AMBER_DK, margin=(0.01, 0.01, 0.01, 0.01))
    add_arrow(slide, vg_x + 0.86, gy + 0.29, vg_x + 0.96, gy + 0.29, color=C_AMBER_DK, width_pt=1.15)
    add_arrow(slide, vg_x + 1.83, gy + 0.29, vg_x + 1.93, gy + 0.29, color=C_AMBER_DK, width_pt=1.15)
    add_textbox(slide, vg_x + 0.04, vg_y + 1.56, vg_w - 0.08, 0.34, "100% syntactically valid spans", font_pt=12.0, bold=True, color=C_INK)

    # Arrows Input -> View D / View G
    add_poly_arrow(slide, [(ax + aw, oy + 2.38), (bx - 0.12, oy + 2.38), (bx - 0.12, vd_y + vd_h / 2.0), (vd_x - 0.02, vd_y + vd_h / 2.0)], color=C_ARROW, width_pt=1.5)
    add_poly_arrow(slide, [(ax + aw, oy + 3.08), (bx - 0.12, oy + 3.08), (bx - 0.12, vg_y + vg_h / 2.0), (vg_x - 0.02, vg_y + vg_h / 2.0)], color=C_ARROW, width_pt=1.5)

    # --- (c) Bijective Candidates ---
    cx, cw = 5.86, 2.50

    # Parallel Output y_D
    yd_y, yd_h = oy + 0.76, 1.94
    add_round_rect(slide, cx, yd_y, cw, yd_h, fill=C_GREEN_BG, border=C_GREEN_BD, border_pt=1.45, radius=0.09)
    add_textbox(slide, cx + 0.06, yd_y + 0.07, cw - 0.12, 0.34, "Parallel Output y_D", font_pt=14, bold=True, color=C_GREEN_DK)
    add_textbox(slide, cx + 0.10, yd_y + 0.42, cw - 0.20, 0.24, "Slots (8 BIO tags):", font_pt=11.0, color=C_MUTED, align=PP_ALIGN.LEFT)

    bio8 = ["B-ac", "O", "O", "O", "O", "O", "B-ac", "O"]
    b_ws = [0.43, 0.215, 0.215, 0.215, 0.215, 0.215, 0.43, 0.215]
    b_gap = 0.028
    bx0 = cx + (cw - (sum(b_ws) + b_gap * 7)) / 2.0
    for b_lbl, bw_i in zip(bio8, b_ws):
        is_b = b_lbl != "O"
        add_round_rect(
            slide, bx0, yd_y + 0.70, bw_i, 0.34, text=b_lbl,
            fill=C_GREEN_BG2 if is_b else C_WHITE,
            border=C_GREEN_BD if is_b else C_BORDER,
            border_pt=1.2 if is_b else 0.9,
            font_pt=9.8, bold=is_b, color=C_GREEN_DK if is_b else C_INK,
            radius=0.16, margin=(0.0, 0.0, 0.0, 0.0),
        )
        bx0 += bw_i + b_gap
    add_textbox(
        slide, cx + 0.06, yd_y + 1.14, cw - 0.12, 0.68,
        "Intents: {aircraft, airport,\nquantity} ✓",
        font_pt=12.3, bold=True, color=C_GREEN_DK,
    )

    # Canonical JSON y_G
    yg_y, yg_h = oy + 3.16, 1.94
    add_round_rect(slide, cx, yg_y, cw, yg_h, fill=C_AMBER_BG, border=C_AMBER_BD, border_pt=1.45, radius=0.09)
    add_textbox(slide, cx + 0.06, yg_y + 0.07, cw - 0.12, 0.34, "Canonical JSON y_G", font_pt=14, bold=True, color=C_AMBER_DK)
    add_textbox(
        slide, cx + 0.05, yg_y + 0.44, cw - 0.10, 0.54,
        'Slots: ["m80", 1, "ac", ""],\n["dh8", 1, "ac", ""]',
        font_pt=11.2, color=C_INK,
    )
    add_textbox(
        slide, cx + 0.05, yg_y + 1.02, cw - 0.10, 0.32,
        'Intents: ["aircraft", "airport"]',
        font_pt=11.3, bold=True, color=C_INK,
    )
    add_round_rect(
        slide, cx + 0.20, yg_y + 1.42, cw - 0.40, 0.38,
        text="quantity ✗ (early stop)",
        fill=C_ROSE_BG, border=C_ROSE_BD, border_pt=1.25,
        font_pt=11.6, bold=True, color=C_ROSE_DK, radius=0.18,
    )

    # Bijection double-headed arrow
    add_arrow(slide, cx + cw / 2.0, yd_y + yd_h + 0.02, cx + cw / 2.0, yg_y - 0.02, color=C_INK, width_pt=1.5, head=True, tail=True)
    add_round_rect(
        slide, cx + cw / 2.0 - 0.72, yd_y + yd_h + 0.09, 1.44, 0.28,
        text="1-to-1 Bijection", fill=C_WHITE, border=None, font_pt=11.5, bold=True, color=C_INK,
    )

    # Arrows View D -> y_D & View G -> y_G (centered cleanly in gap 5.42..5.86)
    add_arrow(slide, vd_x + vd_w, yd_y + yd_h / 2.0, cx - 0.02, yd_y + yd_h / 2.0, color=C_ARROW, width_pt=1.5)
    add_textbox(slide, bx + bw - 0.04, yd_y + yd_h / 2.0 - 0.50, 0.52, 0.44, "BIO-CRF\n& Intent", font_pt=8.8, color=C_MUTED)
    add_arrow(slide, vg_x + vg_w, yg_y + yg_h / 2.0, cx - 0.02, yg_y + yg_h / 2.0, color=C_ARROW, width_pt=1.5)

    # --- (d) Decision Diamond + Subset Consensus + Margin PoE ---
    dx, dy, dw, dh = 8.54, oy + 2.38, 1.18, 1.08
    add_diamond(slide, dx, dy, dw, dh, "Views\nAgree?", fill=C_BLUE_BG, border=C_BLUE_BD, font_pt=11.2, bold=True)

    add_poly_arrow(slide, [(cx + cw, yd_y + yd_h / 2.0), (dx + dw / 2.0, yd_y + yd_h / 2.0), (dx + dw / 2.0, dy - 0.02)], color=C_ARROW, width_pt=1.45)
    add_poly_arrow(slide, [(cx + cw, yg_y + yg_h / 2.0), (dx + dw / 2.0, yg_y + yg_h / 2.0), (dx + dw / 2.0, dy + dh + 0.02)], color=C_ARROW, width_pt=1.45)

    # Subset Consensus Box (lowered cleanly below Agree path!)
    vx, vw = 9.88, 1.66
    sc_y, sc_h = oy + 2.22, 1.44
    add_round_rect(slide, vx, sc_y, vw, sc_h, fill=C_BLUE_BG, border=C_BLUE_BD, border_pt=1.4, radius=0.10)
    add_textbox(
        slide, vx + 0.04, sc_y + 0.07, vw - 0.08, 0.54,
        "Subset Consensus\n(If I_G ⊊ I_D)",
        font_pt=11.8, bold=True, color=C_BLUE_DK,
    )
    add_textbox(
        slide, vx + 0.04, sc_y + 0.65, vw - 0.08, 0.72,
        "Exact-|I_D| check\n→ quantity ✓\n→ Accept I_D",
        font_pt=11.0, color=C_INK,
    )

    poe_y, poe_h = oy + 4.04, 1.12
    add_round_rect(slide, vx, poe_y, vw, poe_h, fill=C_CHIP_BG, border=C_BORDER, border_pt=1.4, radius=0.10)
    add_textbox(
        slide, vx + 0.04, poe_y + 0.06, vw - 0.08, 0.44,
        "Margin PoE\n(Fallback)",
        font_pt=11.8, bold=True, color=C_INK,
    )
    add_textbox(slide, vx + 0.12, poe_y + 0.52, 0.38, 0.24, "Δ_D", font_pt=11.0, bold=True, color=C_GREEN_DK, align=PP_ALIGN.LEFT)
    add_round_rect(slide, vx + 0.52, poe_y + 0.56, 0.56, 0.15, fill=C_GREEN_BG2, border=C_GREEN_BD, border_pt=1.0, radius=0.2)
    add_textbox(slide, vx + 0.12, poe_y + 0.78, 0.38, 0.24, "Δ_G", font_pt=11.0, bold=True, color=C_AMBER_DK, align=PP_ALIGN.LEFT)
    add_round_rect(slide, vx + 0.52, poe_y + 0.82, 0.94, 0.15, fill=C_AMBER_BG2, border=C_AMBER_BD, border_pt=1.0, radius=0.2)

    # Disagree arrow into Subset Consensus + down to Margin PoE
    add_arrow(slide, dx + dw, dy + dh / 2.0, vx - 0.02, dy + dh / 2.0, color=C_ARROW, width_pt=1.45)
    add_textbox(slide, dx + dw * 0.56, dy + dh + 0.04, 0.88, 0.42, "Disagree:\nIntents", font_pt=10.2, bold=True, color=C_MUTED, align=PP_ALIGN.LEFT)
    add_arrow(slide, vx + vw / 2.0, sc_y + sc_h, vx + vw / 2.0, poe_y - 0.02, color=C_ARROW, width_pt=1.35)
    add_textbox(slide, vx + vw / 2.0 + 0.06, sc_y + sc_h + 0.04, 0.82, 0.28, "else / fallback", font_pt=9.4, italic=True, color=C_MUTED, align=PP_ALIGN.LEFT)

    # --- Final Frame y_hat ---
    fx, fy, fw, fh = 11.74, oy + 0.98, 1.42, 3.24
    add_round_rect(slide, fx, fy, fw, fh, fill=C_WHITE, border=C_INK, border_pt=1.6, radius=0.08)
    add_textbox(slide, fx + 0.04, fy + 0.10, fw - 0.08, 0.54, "Final\nFrame ŷ", font_pt=14, bold=True, color=C_INK)
    add_round_rect(
        slide, fx + 0.09, fy + 0.74, fw - 0.18, 0.96,
        text="Slots:\nm80, dh8\n(aircraft) ✓",
        fill=C_LIGHT_BG, border=C_BORDER, border_pt=1.05,
        font_pt=11.2, color=C_INK, radius=0.12,
    )
    add_round_rect(
        slide, fx + 0.09, fy + 1.88, fw - 0.18, 1.20,
        text="Intents:\n{aircraft,\nairport,\nquantity} ✓",
        fill=C_GREEN_BG, border=C_GREEN_BD, border_pt=1.2,
        font_pt=11.0, bold=True, color=C_GREEN_DK, radius=0.12,
    )

    # Top Agree path cleanly routed ABOVE Subset Consensus (sc_y = oy + 2.22, agree_y = oy + 1.72!)
    agree_y = fy + 0.88  # = oy + 1.86 -> well above sc_y = oy + 2.22!
    agree_x = dx + dw * 0.72
    add_poly_arrow(
        slide,
        [(agree_x, dy + dh * 0.22), (agree_x, agree_y), (fx - 0.02, agree_y)],
        color=C_GREEN_DK, width_pt=1.55,
    )
    add_textbox(
        slide, agree_x + 0.04, agree_y - 0.36, 2.20, 0.34,
        "Agree: Slots (0 Cost)", font_pt=11.2, bold=True, color=C_GREEN_DK, align=PP_ALIGN.LEFT,
    )

    # Arrows from Subset Consensus & Margin PoE -> Final Frame Intents
    add_arrow(slide, vx + vw, sc_y + sc_h / 2.0, fx - 0.02, sc_y + sc_h / 2.0, color=C_ARROW, width_pt=1.45)
    add_poly_arrow(
        slide,
        [(vx + vw, poe_y + poe_h / 2.0), (fx - 0.11, poe_y + poe_h / 2.0), (fx - 0.11, fy + 2.68), (fx - 0.02, fy + 2.68)],
        color=C_ARROW, width_pt=1.45,
    )

    # --- Bottom panel captions (a), (b), (c), (d) ---
    cap_y = oy + 5.48
    add_textbox(slide, ax - 0.06, cap_y, aw + 0.12, 0.40, "(a) Input Utterance x", font_pt=13.5, bold=True, color=C_INK)
    add_textbox(slide, bx, cap_y, bw, 0.40, "(b) Complementary LoRA Views", font_pt=13.5, bold=True, color=C_INK)
    add_textbox(slide, cx, cap_y, cw, 0.40, "(c) Bijective Candidates", font_pt=13.5, bold=True, color=C_INK)
    add_textbox(slide, dx - 0.10, cap_y, (fx + fw) - dx + 0.10, 0.40, "(d) Consensus Verification & Margin PoE", font_pt=13.5, bold=True, color=C_INK)


def export_pptx_to_pdf(pptx_path: Path, out_pdf: Path):
    """Export PPTX to lossless vector PDF using Microsoft PowerPoint COM, with LibreOffice fallback."""
    try:
        import win32com.client
        ppt = win32com.client.Dispatch("PowerPoint.Application")
        pres = ppt.Presentations.Open(str(pptx_path.resolve()), WithWindow=False)
        try:
            pres.SaveAs(str(out_pdf.resolve()), 32)
        finally:
            pres.Close()
            ppt.Quit()
        if out_pdf.exists():
            print("Exported vector PDF via Microsoft PowerPoint:", out_pdf)
            return
    except Exception as exc:
        print("PowerPoint COM export fallback -> LibreOffice:", exc)

    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(out_pdf.parent), str(pptx_path)],
        check=True,
    )
    print("Exported vector PDF via LibreOffice:", out_pdf)


def crop_slide_to_pdf(src_pdf: Path, page_idx: int, out_pdf: Path, preview_png: Path, pad_pt: float = 8.0):
    """Losslessly crop one vector PDF page onto a clean (0,0,w,h) PDF page + render high-DPI PNG preview."""
    doc = fitz.open(str(src_pdf))
    page = doc[page_idx]
    rects = []
    for d in page.get_drawings():
        r = d.get("rect")
        if r and not r.is_empty:
            if r.width < page.rect.width * 0.98 or r.height < page.rect.height * 0.98:
                rects.append(r)
    for b in page.get_text("blocks"):
        r = fitz.Rect(b[:4])
        if not r.is_empty:
            rects.append(r)
    if not rects:
        crop = page.rect
    else:
        crop = rects[0]
        for r in rects[1:]:
            crop |= r
        crop = fitz.Rect(
            max(0.0, crop.x0 - pad_pt),
            max(0.0, crop.y0 - pad_pt),
            min(page.rect.width, crop.x1 + pad_pt),
            min(page.rect.height, crop.y1 + pad_pt),
        )

    out_doc = fitz.open()
    new_page = out_doc.new_page(width=crop.width, height=crop.height)
    new_page.show_pdf_page(new_page.rect, doc, page_idx, clip=crop)
    out_doc.save(str(out_pdf), deflate=True)

    pix = new_page.get_pixmap(dpi=240)
    pix.save(str(preview_png))
    print(f"Cropped slide {page_idx+1} -> {out_pdf.name} ({crop.width:.1f}x{crop.height:.1f} pt, origin=0,0)")
    out_doc.close()
    doc.close()


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    build_slide1_fig1(prs)
    build_slide2_fig2(prs)
    prs.save(str(PPTX_PATH))
    print("Saved editable 2-slide PPTX:", PPTX_PATH)

    full_pdf = PREVIEW_DIR / "paper2_figures_editable.pdf"
    export_pptx_to_pdf(PPTX_PATH, full_pdf)
    crop_slide_to_pdf(full_pdf, 0, FIG1_PDF, PREVIEW_DIR / "fig1_preview.png", pad_pt=8.0)
    crop_slide_to_pdf(full_pdf, 1, FIG2_PDF, PREVIEW_DIR / "fig2_preview.png", pad_pt=8.0)


if __name__ == "__main__":
    main()
