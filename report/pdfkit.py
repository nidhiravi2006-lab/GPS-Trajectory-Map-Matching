"""Shared ReportLab styles/helpers for the PathSnap PDFs."""
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, Table, TableStyle

F = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", F + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", F + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", F + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DVM", F + "DejaVuSansMono.ttf"))
registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")

ss = getSampleStyleSheet()
BLUE = colors.HexColor("#1f4e79")
body = ParagraphStyle("b", parent=ss["Normal"], fontName="DV", fontSize=9.5, leading=13.5, spaceAfter=5)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5)
cell = ParagraphStyle("c", parent=body, fontSize=7.6, leading=9.4, spaceAfter=0)
cellb = ParagraphStyle("cb", parent=cell, fontName="DV-B", textColor=colors.white)
h1 = ParagraphStyle("h1", parent=body, fontName="DV-B", fontSize=14, leading=18, textColor=BLUE, spaceBefore=10, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=body, fontName="DV-B", fontSize=11, leading=14, textColor=BLUE, spaceBefore=8, spaceAfter=4, keepWithNext=1)
h3 = ParagraphStyle("h3", parent=body, fontName="DV-B", fontSize=9.8, leading=13, spaceBefore=5, spaceAfter=2, keepWithNext=1)
title = ParagraphStyle("t", parent=body, fontName="DV-B", fontSize=20, leading=25, alignment=TA_CENTER, textColor=BLUE)
sub = ParagraphStyle("st", parent=body, fontSize=11, leading=15, alignment=TA_CENTER)
cap = ParagraphStyle("cap", parent=small, fontName="DV-I", alignment=TA_CENTER, spaceAfter=8)
bul = ParagraphStyle("bul", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2)
ph = ParagraphStyle("ph", parent=body, textColor=colors.HexColor("#8a5a00"), alignment=TA_CENTER, fontName="DV-B")


def P(t, s=body):
    return Paragraph(t, s)


def B(items):
    return [Paragraph(i, bul, bulletText="•") for i in items]


def QA(q, a):
    return [P(f"<b>{q}</b>", ParagraphStyle("q", parent=body, spaceAfter=1, keepWithNext=1)), P(a)]


def T(rows, widths, header=True, zebra=True, fs=None):
    st_c = cell if fs is None else ParagraphStyle("cx", parent=cell, fontSize=fs, leading=fs * 1.25)
    st_h = cellb if fs is None else ParagraphStyle("cbx", parent=cellb, fontSize=fs, leading=fs * 1.25)
    data = [[Paragraph(str(c), st_h if (header and r == 0) else st_c) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b7c3")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), BLUE))
    if zebra:
        for r in range(1, len(rows)):
            if r % 2 == 0:
                st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#eef2f7")))
    t.setStyle(TableStyle(st))
    return t


def fig(path, width_cm, caption, max_h_cm=None):
    w, h = PILImage.open(path).size
    W = width_cm * cm
    H = W * h / w
    if max_h_cm and H > max_h_cm * cm:
        H = max_h_cm * cm; W = H * w / h
    return KeepTogether([Image(str(path), width=W, height=H), P(caption, cap)])


def placeholder(text, height_cm=4):
    t = Table([[Paragraph(f"[SCREENSHOT TO ADD]<br/>{text}", ph)]], colWidths=[16.5 * cm], rowHeights=[height_cm * cm])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#c58b00")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff8e6"))]))
    return t


def footer_fn(label):
    def footer(c, d):
        c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.grey)
        c.drawString(1.8 * cm, 1.1 * cm, label)
        c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {d.page}")
        c.restoreState()
    return footer
