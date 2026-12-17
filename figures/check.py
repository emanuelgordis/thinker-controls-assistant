"""Compare a figure drawn by this repository with the paper's own file of the same name in paper_figures/.

Both PDFs are rasterised by PDFium (pypdfium2) at 150 dpi and compared pixel by pixel: identical pixels mean the same marks,
text and layout. Their bytes are not compared, because a PDF records when it was made and embeds fonts subset by whatever
fontTools version is installed, even when the page drawn is the same.

A figure whose numbers are computed when it is drawn can come out a few hundred-thousandths of a point apart on two machines
(floating-point rounding); that changes a few pixels by a level or two. Such a figure counts as the same up to rounding when
no pixel changes by more than NOISE (8 of 255 levels). Moving text or marks by even a twentieth of a point changes edge
pixels by more than that.

    from figures.check import compare, describe
    print(describe(compare('outputs/figures/M3_ad.pdf')))
"""
import re
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1] / 'paper_figures'
DPI = 150
NOISE = 8   # of 255 levels: the most any pixel may change for the same drawing up to rounding


def _maker(creator):
    """The program that made a PDF, from its Creator field: 'matplotlib 3.10.8', 'Chrome 131.0.6778.85', ..."""
    m = re.search(r'Matplotlib v([\d.]+)', creator) or re.search(r'Chrome/([\d.]+)', creator)
    return (('matplotlib ' if 'Matplotlib' in creator else 'Chrome ') + m.group(1)) if m else (creator or 'unknown')


def _raster(pdf):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    try:
        page = doc[0]
        pixels = page.render(scale=DPI / 72).to_numpy().copy()
        return pixels, tuple(round(x, 2) for x in page.get_size()), _maker(doc.get_metadata_dict().get('Creator', ''))
    finally:
        doc.close()


def compare(pdf):
    """Compare a drawn PDF with paper_figures/<its name>. Returns a dict: same (every pixel at DPI), rounding (not the same, but
    no pixel changes by more than NOISE), differing (share of pixels that differ) and worst (largest change, of 255; both None
    when the page sizes differ), each page's size in points and the program that made each file."""
    pdf = Path(pdf)
    a, size_paper, made_paper = _raster(PAPER_DIR / pdf.name)
    b, size_drawn, made_drawn = _raster(pdf)
    differing = worst = None
    if a.shape == b.shape:
        d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=-1)
        differing, worst = float((d > 0).mean()), int(d.max())
    return dict(name=pdf.name, same=worst == 0, rounding=worst is not None and 0 < worst <= NOISE, differing=differing,
                worst=worst, size_paper=size_paper, size_drawn=size_drawn, made_paper=made_paper, made_drawn=made_drawn)


def describe(r):
    """One line for a comparison."""
    if r['same']:
        return f"identical to the paper's {r['name']} (every pixel at {DPI} dpi)"
    if r['rounding']:
        return (f"the same as the paper's {r['name']} up to rounding: {r['differing']:.3%} of pixels at {DPI} dpi differ, "
                f"none by more than {r['worst']}/255")
    how = (f"{r['differing']:.2%} of pixels at {DPI} dpi differ, by up to {r['worst']}/255" if r['differing'] is not None
           else f"page {r['size_drawn']} pt, the paper's {r['size_paper']} pt")
    made = f"; the paper's file was made by {r['made_paper']}, this one by {r['made_drawn']}" if r['made_paper'] != r['made_drawn'] else ''
    return f"DIFFERS from the paper's {r['name']}: {how}{made}"
