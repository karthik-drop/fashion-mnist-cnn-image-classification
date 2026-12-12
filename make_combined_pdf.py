"""Renders the PPT to PDF pages (one page per slide) and merges it with the report: PPT first, then report."""
import os
import pymupdf
from pptx import Presentation
from pptx.util import Emu
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
import io

BASE = os.path.dirname(os.path.abspath(__file__))
PX = 72 / 914400  # EMU -> points
REG = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
fonts = {False: pymupdf.Font(fontfile=REG), True: pymupdf.Font(fontfile=BOLD)}

def rgb(c):
    return tuple(v / 255 for v in (c[0], c[1], c[2]))

def wrap(text, font, size, width):
    lines = []
    for part in text.split("\n"):
        cur = ""
        for word in part.split(" "):
            t = (cur + " " + word).strip() if cur else word
            if font.text_length(t, fontsize=size) <= width or not cur:
                cur = t
            else:
                lines.append(cur); cur = word
        lines.append(cur)
    return lines

def draw_paras(page, paras, x, y, w, h=None, anchor_mid=False):
    """paras: list of (text, size, bold, color, align, space_after). Returns end y."""
    blocks, total = [], 0
    for text, size, bold, color, align, sa in paras:
        f = fonts[bool(bold)]
        lines = wrap(text, f, size, w)
        blocks.append((lines, size, bold, color, align, sa, f))
        total += len(lines) * size * 1.2 + sa
    cy = y + ((h - total) / 2 if anchor_mid and h else 0)
    for lines, size, bold, color, align, sa, f in blocks:
        for ln in lines:
            cy += size * 1.2
            tw = f.text_length(ln, fontsize=size)
            px = x + (w - tw) / 2 if align == PP_ALIGN.CENTER else x
            tw_ = pymupdf.TextWriter(page.rect)
            tw_.append((px, cy - size * 0.25), ln, font=f, fontsize=size)
            tw_.write_text(page, color=color)
        cy += sa
    return cy

def para_spec(p, default_color=(0.27, 0.27, 0.27)):
    size = p.font.size.pt if p.font.size else 18
    color = rgb(p.font.color.rgb) if p.font.color and p.font.color.type is not None else default_color
    return (p.text, size, p.font.bold, color, p.alignment, p.space_after.pt if p.space_after else 0)

prs = Presentation(f"{BASE}/Image_Classification_Presentation.pptx")
W, H = prs.slide_width * PX, prs.slide_height * PX
ppt_pdf = pymupdf.open()
for slide in prs.slides:
    page = ppt_pdf.new_page(width=W, height=H)
    for sh in slide.shapes:
        x, y, w, h = sh.left * PX, sh.top * PX, sh.width * PX, sh.height * PX
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            page.insert_image(pymupdf.Rect(x, y, x + w, y + h), stream=sh.image.blob)
        elif sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
            fill = rgb(sh.fill.fore_color.rgb)
            rounded = "ROUNDED" in str(sh.auto_shape_type)
            page.draw_rect(pymupdf.Rect(x, y, x + w, y + h), color=None, fill=fill, radius=0.1 if rounded else None)
            if sh.text_frame.text.strip():
                paras = [para_spec(p, (1, 1, 1)) for p in sh.text_frame.paragraphs]
                draw_paras(page, paras, x + 7, y, w - 14, h, anchor_mid=True)
        elif sh.has_text_frame:
            paras = [para_spec(p) for p in sh.text_frame.paragraphs]
            draw_paras(page, paras, x + 7, y + 4, w - 14)
        elif sh.has_table:
            t = sh.table
            cy = y
            for r, row in enumerate(t.rows):
                cx = x
                rh = row.height * PX
                for c, col in enumerate(t.columns):
                    cw = col.width * PX
                    cell = t.cell(r, c)
                    rect = pymupdf.Rect(cx, cy, cx + cw, cy + rh)
                    page.draw_rect(rect, color=(0.5, 0.5, 0.5), fill=(0.80, 0.86, 0.95) if r == 0 else (1, 1, 1), width=0.8)
                    p = cell.text_frame.paragraphs[0]
                    size = p.font.size.pt if p.font.size else 16
                    draw_paras(page, [(cell.text, size, p.font.bold, (0.1, 0.1, 0.1), None, 0)], cx + 6, cy, cw - 12, rh, anchor_mid=True)
                    cx += cw
                cy += rh

out = pymupdf.open()
out.insert_pdf(ppt_pdf)
report = pymupdf.open(f"{BASE}/Live_Project_Report.pdf")
out.insert_pdf(report)
# clickable link on the title slide and in the report
URL = "https://github.com/karthik-drop/fashion-mnist-cnn-image-classification"
for pno in range(len(out)):
    for r in out[pno].search_for(URL) or out[pno].search_for(URL.replace("-", "\u00ad")):
        out[pno].insert_link({"kind": pymupdf.LINK_URI, "from": r, "uri": URL})
out.set_metadata({"title": "Image Classification on Fashion-MNIST: Presentation and Report", "author": "Reddy Krishna Sri Karthik Chowdary"})
dest = f"{BASE}/Live_Project_Presentation_and_Report.pdf"
out.save(dest, deflate=True, garbage=3)
print("pages:", len(out), "(slides:", len(ppt_pdf), ", report:", len(report), ")")
